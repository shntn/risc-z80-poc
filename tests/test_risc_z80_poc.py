"""risc_z80_poc の波形生成 (cocotb)

決まったプログラムを実行して波形を出力する。動作の合否判定(assert)は
Veryl の #[test] で行い、こちらでは行わない。

実行方法 (プロジェクトルートで venv を有効化した状態):
    python tests/test_risc_z80_poc.py                    # 既定プログラムを実行
    python tests/test_risc_z80_poc.py 3E 01 47 76        # 16進バイト列を直接指定
    python tests/test_risc_z80_poc.py -f prog.bin        # バイナリファイル
    python tests/test_risc_z80_poc.py -f prog.hex -c 32  # 16進テキスト, 32サイクル実行
    python tests/test_risc_z80_poc.py 3E01 4776 -o wave/ld.fst
    # LD B,(IX+1) を単体で実行(IX=0020, 0x0021 に AB を置く)
    python tests/test_risc_z80_poc.py DD 46 01 76 -r IX=0020 -m 0x21=AB
    # Z=1 の状態から実行する
    python tests/test_risc_z80_poc.py 20 02 00 00 76 -F 40
    python tests/test_risc_z80_poc.py @opts.txt          # オプションをファイルから読む
    # または pytest をインストールしていれば(既定プログラムのみ)
    pytest tests/

オプション:
    BYTES            16進バイト列(空白区切り, "3E01" のような連結や "0x3E" も可)
    -f, --file FILE  プログラムファイル。.bin は生バイナリ、それ以外は16進テキスト
                     (; または # 以降はコメント)
    -b, --base ADDR  ロード先アドレス(既定 0)
    -c, --cycles N   リセット解除後に実行するサイクル数(既定 16)
    -o, --wave PATH  波形の出力先(既定 wave/risc_z80_poc_tb.fst)
    -r, --reg NAME=VALUE
                     レジスタの初期値(VALUE は16進, 複数指定可, 未指定は 0)
                     16bit: BC DE HL AF IX IY SP IR
                     8bit : B C D E H L A F I R (ペアの上位/下位に入る)
                     同じレジスタへの指定は後に書いたものが優先
    -m, --mem ADDR=BYTES
                     ADDR から BYTES(16進バイト列)を書き込む(複数指定可)
                     ADDR は --base と同じ書式(0x 付きで16進)
                     プログラムや他の -m と範囲が重なるとエラー
    -F, --flag VALUE フラグの初期値(16進 8bit, 既定 0)。i_flag_init に与える
                     ビット: S=80 Z=40 H=10 P/V=04 N=02 C=01 (例: 41 で Z=1,C=1)
                     -r F=.. / AF=.. はレジスタファイル側の値で、こちらとは別
    @FILE            FILE に書いたオプションを読み込む。書き方はコマンドラインと同じで、
                     複数行に分けてよい(; または # 以降はコメント)。例:
                         DD 46 01 76     ; LD B,(IX+1) / HALT
                         -r IX=0020
                         -m 0x21=AB
                         -F 40
                         -c 20

`veryl build` で target/risc-z80-poc.sv を生成してから Verilator でビルドし、
波形を wave/ 以下に出力する。
"""

import argparse
import json
import os
import re
import shlex
import subprocess
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge

PROJ_DIR = Path(__file__).resolve().parent.parent
TEST_DIR = Path(__file__).resolve().parent

MEM_SIZE = 0x10000

# RiscZ80Pkg::Regs の番号
REG_PAIRS = {
    "BC": 1, "DE": 2, "HL": 3, "AF": 4,
    "IX": 5, "IY": 6, "SP": 7, "IR": 8,
}
# 8bit レジスタ名 → (ペア番号, ビット位置)
REG_BYTES = {
    "B": (1, 8), "C": (1, 0),
    "D": (2, 8), "E": (2, 0),
    "H": (3, 8), "L": (3, 0),
    "A": (4, 8), "F": (4, 0),
    "I": (8, 8), "R": (8, 0),
}
REG_NUM = 9  # i_reg_init の要素数(添字 0 は NONE)

# 引数で指定がないときに実行するプログラム
DEFAULT_PROGRAM = [
    0x3E, 0x01,  # LD A,0x01
    0x47,        # LD B,A
    0x76,        # HALT
]
DEFAULT_CYCLES = 16
DEFAULT_WAVE = PROJ_DIR / "wave" / "risc_z80_poc_tb.fst"

HALT_OPCODE = 0x76

# PipeSignals (packed struct) のフィールド幅。宣言順(MSB 側から)に並べる。
# cocotb からは sig_wb が1本のビット列に見えるので、ここから位置を計算して切り出す。
# RTL の構造体を変えたらここも合わせる(総ビット数が合わなければ実行時にエラーにする)。
CTRL_WIDTH = 18  # CtrlSignals 全体
PIPE_FIELDS = [
    ("ctrl", CTRL_WIDTH),
    # dec: DecodeInfo
    ("instr", 32), ("instr_len", 3),
    ("rs1i", 4), ("rs1hl", 2), ("rs2i", 4), ("rs2hl", 2), ("addri", 4), ("imm", 16),
    # data
    ("addr", 16), ("mem", 16), ("flag", 8),
    ("rs1", 16), ("rs2", 16), ("tmp", 16), ("result", 16), ("pc", 16),
]
PIPE_WIDTH = sum(w for _, w in PIPE_FIELDS)


def _pipe_field_pos() -> dict[str, tuple[int, int]]:
    """{フィールド名: (LSB 位置, 幅)}"""
    pos: dict[str, tuple[int, int]] = {}
    lsb = PIPE_WIDTH
    for name, width in PIPE_FIELDS:
        lsb -= width
        pos[name] = (lsb, width)
    return pos


PIPE_POS = _pipe_field_pos()


def pipe_field(value: int, name: str) -> int:
    """PipeSignals の整数値から指定フィールドを取り出す"""
    lsb, width = PIPE_POS[name]
    return (value >> lsb) & ((1 << width) - 1)


def pack_reg_init(regs: dict[int, int]) -> int:
    """{Regs 番号: 値} を i_reg_init (logic [8:0][15:0]) の整数値にまとめる"""
    v = 0
    for idx, val in regs.items():
        v |= (val & 0xFFFF) << (16 * idx)
    return v


async def load_bytes(dut, data: list[int], base: int = 0) -> None:
    """ロードポートからメモリに書き込む(1クロック1バイト)"""
    dut.i_load_we.value = 1
    for i, byte in enumerate(data):
        dut.i_load_addr.value = base + i
        dut.i_load_data.value = byte
        await RisingEdge(dut.clk)
    dut.i_load_we.value = 0


async def run(
    dut,
    program: list[int],
    cycles: int,
    base: int = 0,
    regs: dict[int, int] | None = None,
    mem: list[tuple[int, list[int]]] | None = None,
    flag: int = 0,
) -> None:
    """レジスタ初期値とメモリを設定し、リセット解除後 cycles サイクル実行する"""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst.value = 1
    dut.i_load_we.value = 0
    dut.i_load_addr.value = 0
    dut.i_load_data.value = 0
    # レジスタはリセット中に i_reg_init の値になる
    dut.i_reg_init.value = pack_reg_init(regs or {})
    # フラグはリセット中に i_flag_init の値になる
    dut.i_flag_init.value = flag
    # メモリはロードポートで書き込むので i_mem_init は使わない
    dut.i_mem_init_en.value = 0
    dut.i_mem_init.value = 0

    await load_bytes(dut, program, base)
    for addr, data in mem or []:
        await load_bytes(dut, data, addr)

    await RisingEdge(dut.clk)
    dut.rst.value = 0
    await count_retired(dut, cycles)


async def count_retired(dut, cycles: int) -> None:
    """cycles サイクル実行しながら、WB ステージに届いた命令数を数える

    - サイクル数: リセット解除後のクロック立ち上がりの回数
    - 実行命令数: WB ステージに入った命令(instr_len != 0)の数。NOP と HALT も含む。
      バブルや flush で消えた命令は instr_len = 0 になるので数えない
    - 完了: HALT が WB ステージに入ったサイクル。それ以降は数えない
    """
    if len(dut.sig_wb) != PIPE_WIDTH:
        raise RuntimeError(
            f"sig_wb の幅 {len(dut.sig_wb)} が PIPE_FIELDS の合計 {PIPE_WIDTH} と一致しない"
            "(PipeSignals を変えたら PIPE_FIELDS も直す)"
        )

    retired = 0
    halt_cycle: int | None = None
    for cycle in range(1, cycles + 1):
        await RisingEdge(dut.clk)
        await ReadOnly()
        if halt_cycle is not None:
            continue
        value = dut.sig_wb.value
        if not value.is_resolvable:
            continue
        v = value.to_unsigned()
        if pipe_field(v, "instr_len") == 0:
            continue
        retired += 1
        if pipe_field(v, "instr") >> 24 == HALT_OPCODE:
            halt_cycle = cycle

    if halt_cycle is None:
        dut._log.warning(
            f"HALT が WB に届かないまま {cycles} サイクルで終了"
            f"(実行命令数 {retired})。-c を増やす"
        )
    else:
        dut._log.info(
            f"実行完了: 実行命令数 {retired} (HALT を含む), "
            f"サイクル数 {halt_cycle}, CPI {halt_cycle / retired:.2f}"
        )


@cocotb.test()
async def risc_z80_poc_tb(dut):
    """ランナーから環境変数で渡された条件で実行する(未指定なら既定プログラム)"""
    env = os.environ.get("RZ80_PROGRAM")
    program = list(bytes.fromhex(env)) if env is not None else DEFAULT_PROGRAM
    cycles = int(os.environ.get("RZ80_CYCLES", DEFAULT_CYCLES))
    base = int(os.environ.get("RZ80_BASE", 0))
    regs = {int(k): v for k, v in json.loads(os.environ.get("RZ80_REGS", "{}")).items()}
    mem = [(addr, list(bytes.fromhex(data)))
           for addr, data in json.loads(os.environ.get("RZ80_MEM", "[]"))]
    flag = int(os.environ.get("RZ80_FLAG", 0))
    await run(dut, program, cycles=cycles, base=base, regs=regs, mem=mem, flag=flag)


# ------------------------------------------------------------
# ランナー
# ------------------------------------------------------------
def fst_lib_args() -> list[str]:
    """Verilator の FST 出力に必要な lz4 のパスを Homebrew から取得する"""
    try:
        prefix = subprocess.run(
            ["brew", "--prefix"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return []
    return ["-CFLAGS", f"-I{prefix}/include", "-LDFLAGS", f"-L{prefix}/lib"]


def parse_hex_tokens(tokens: list[str]) -> list[int]:
    """16進トークン列をバイト列に変換する("3E", "0x3E", "3E01" を許容)"""
    data: list[int] = []
    for tok in tokens:
        t = tok.strip().removeprefix("0x").removeprefix("0X").replace("_", "")
        if not t:
            continue
        if len(t) % 2:
            t = "0" + t
        try:
            data.extend(bytes.fromhex(t))
        except ValueError:
            raise ValueError(f"16進として解釈できない: {tok!r}") from None
    return data


def load_program_file(path: Path) -> list[int]:
    """.bin は生バイナリ、それ以外は16進テキスト(; / # 以降はコメント)として読む"""
    if path.suffix.lower() == ".bin":
        return list(path.read_bytes())
    tokens: list[str] = []
    for line in path.read_text().splitlines():
        line = re.split(r"[;#]", line, maxsplit=1)[0]
        tokens.extend(line.replace(",", " ").split())
    return parse_hex_tokens(tokens)


def parse_reg_args(specs: list[str]) -> dict[int, int]:
    """-r NAME=VALUE の並びを {Regs 番号: 値} にまとめる(後の指定が優先)"""
    regs: dict[int, int] = {}
    for spec in specs:
        name, sep, value = spec.partition("=")
        name = name.strip().upper()
        if not sep or not value.strip():
            raise ValueError(f"レジスタ指定は NAME=VALUE の形式: {spec!r}")
        try:
            v = int(value.strip().removeprefix("0x").removeprefix("0X").replace("_", ""), 16)
        except ValueError:
            raise ValueError(f"16進として解釈できない: {spec!r}") from None
        if name in REG_PAIRS:
            if not 0 <= v <= 0xFFFF:
                raise ValueError(f"16bit の範囲外: {spec!r}")
            regs[REG_PAIRS[name]] = v
        elif name in REG_BYTES:
            if not 0 <= v <= 0xFF:
                raise ValueError(f"8bit の範囲外: {spec!r}")
            idx, shift = REG_BYTES[name]
            old = regs.get(idx, 0)
            regs[idx] = (old & ~(0xFF << shift) & 0xFFFF) | (v << shift)
        else:
            raise ValueError(f"未知のレジスタ名: {name!r}")
    return regs


def parse_mem_args(specs: list[str]) -> list[tuple[int, list[int]]]:
    """-m ADDR=BYTES の並びを [(アドレス, バイト列)] にする"""
    mem: list[tuple[int, list[int]]] = []
    for spec in specs:
        addr_s, sep, data_s = spec.partition("=")
        if not sep:
            raise ValueError(f"メモリ指定は ADDR=BYTES の形式: {spec!r}")
        try:
            addr = int(addr_s.strip(), 0)
        except ValueError:
            raise ValueError(f"アドレスとして解釈できない: {spec!r}") from None
        data = parse_hex_tokens(data_s.replace(",", " ").split())
        if not data:
            raise ValueError(f"書き込むデータが空: {spec!r}")
        mem.append((addr, data))
    return mem


def check_mem_layout(
    program: list[int], base: int, mem: list[tuple[int, list[int]]]
) -> None:
    """プログラムと各メモリ指定がメモリに収まり、互いに重ならないことを確認する"""
    regions = [("プログラム", base, len(program))]
    regions += [(f"-m 0x{addr:04X}", addr, len(data)) for addr, data in mem]
    for name, start, size in regions:
        if not 0 <= start < MEM_SIZE or start + size > MEM_SIZE:
            raise ValueError(
                f"{name} がメモリに収まらない: start=0x{start:04X}, size={size}"
            )
    for i, (n1, s1, z1) in enumerate(regions):
        for n2, s2, z2 in regions[i + 1:]:
            if s1 < s2 + z2 and s2 < s1 + z1:
                raise ValueError(
                    f"{n1} (0x{s1:04X}-0x{s1 + z1 - 1:04X}) と "
                    f"{n2} (0x{s2:04X}-0x{s2 + z2 - 1:04X}) の範囲が重なる"
                )


def test_risc_z80_poc(
    program: list[int] | None = None,
    cycles: int = DEFAULT_CYCLES,
    base: int = 0,
    wave: Path = DEFAULT_WAVE,
    regs: dict[int, int] | None = None,
    mem: list[tuple[int, list[int]]] | None = None,
    flag: int = 0,
):
    from cocotb_tools.check_results import get_results
    from cocotb_tools.runner import get_runner

    if program is None:
        program = DEFAULT_PROGRAM
    regs = regs or {}
    mem = mem or []
    check_mem_layout(program, base, mem)
    extra_env = {
        "RZ80_PROGRAM": bytes(program).hex(),
        "RZ80_CYCLES": str(cycles),
        "RZ80_BASE": str(base),
        "RZ80_REGS": json.dumps({str(k): v for k, v in regs.items()}),
        "RZ80_MEM": json.dumps([[addr, bytes(data).hex()] for addr, data in mem]),
        "RZ80_FLAG": str(flag),
    }

    subprocess.run(["veryl", "build"], cwd=PROJ_DIR, check=True)

    # 波形は既定で出力する(WAVES=0 で無効)
    waves = os.environ.get("WAVES", "1") == "1"
    runner = get_runner("verilator")
    runner.build(
        sources=[PROJ_DIR / "target" / "risc-z80-poc.sv"],
        hdl_toplevel="risc_z80_poc",
        build_dir=TEST_DIR / "sim_build",
        # -Wno-fatal: Veryl 生成コードの lint 警告でビルドが止まらないようにする(警告表示は残る)
        # --trace-fst: 波形を VCD ではなく FST で出力する(lz4 が必要)
        # --trace-structs: packed 構造体を1本のバスではなくフィールドごとに出力する
        build_args=["-Wno-fatal", "--trace-fst", "--trace-structs", *fst_lib_args()],
        waves=waves,
        always=True,
    )
    results_xml = runner.test(
        hdl_toplevel="risc_z80_poc",
        test_module="test_risc_z80_poc",
        test_dir=TEST_DIR,
        waves=waves,
        extra_env=extra_env,
    )

    # 波形を出力先へ移動
    dump = TEST_DIR / "dump.fst"
    if waves and dump.exists():
        wave = Path(wave)
        wave.parent.mkdir(parents=True, exist_ok=True)
        dump.replace(wave)
        print(f"波形を出力: {wave}")

    num_tests, num_failed = get_results(results_xml)
    assert num_tests > 0, "テストが1件も実行されなかった"
    assert num_failed == 0, f"{num_failed}/{num_tests} 件のテストが失敗"


class OptionFileParser(argparse.ArgumentParser):
    """@FILE の各行をコマンドラインと同じ規則で分割する(; / # 以降はコメント)"""

    def convert_arg_line_to_args(self, arg_line: str) -> list[str]:
        return shlex.split(re.split(r"[;#]", arg_line, maxsplit=1)[0])


def main() -> None:
    parser = OptionFileParser(
        description="指定したプログラムを risc_z80_poc で実行して波形を出力する",
        fromfile_prefix_chars="@",
    )
    parser.add_argument("bytes", nargs="*", metavar="BYTES",
                        help="16進バイト列 (例: 3E 01 47 76)")
    parser.add_argument("-f", "--file", type=Path,
                        help="プログラムファイル (.bin は生バイナリ, それ以外は16進テキスト)")
    parser.add_argument("-b", "--base", type=lambda x: int(x, 0), default=0,
                        help="ロード先アドレス (既定 0, 0x 付きで16進)")
    parser.add_argument("-c", "--cycles", type=int, default=DEFAULT_CYCLES,
                        help=f"リセット解除後の実行サイクル数 (既定 {DEFAULT_CYCLES})")
    parser.add_argument("-o", "--wave", type=Path, default=DEFAULT_WAVE,
                        help="波形の出力先 (既定 wave/risc_z80_poc_tb.fst)")
    parser.add_argument("-r", "--reg", action="append", default=[], metavar="NAME=VALUE",
                        help="レジスタ初期値 (VALUE は16進, 例: BC=1234, A=55, 複数指定可)")
    parser.add_argument("-m", "--mem", action="append", default=[], metavar="ADDR=BYTES",
                        help="ADDR から16進バイト列を書き込む (例: 0x21=AB, 複数指定可)")
    parser.add_argument("-F", "--flag", type=lambda x: int(x, 16), default=0, metavar="VALUE",
                        help="フラグ初期値 (16進, 例: 40 で Z=1, 既定 0)")
    args = parser.parse_args()

    if args.file and args.bytes:
        parser.error("BYTES と --file は同時に指定できない")
    try:
        if args.file:
            program = load_program_file(args.file)
        elif args.bytes:
            program = parse_hex_tokens(args.bytes)
        else:
            program = DEFAULT_PROGRAM
        regs = parse_reg_args(args.reg)
        mem = parse_mem_args(args.mem)
        if not program:
            parser.error("プログラムが空")
        check_mem_layout(program, args.base, mem)
        if not 0 <= args.flag <= 0xFF:
            raise ValueError(f"フラグは 8bit の範囲で指定する: {args.flag:#x}")
    except (OSError, ValueError) as e:
        parser.error(str(e))

    test_risc_z80_poc(program, cycles=args.cycles, base=args.base,
                      wave=args.wave.resolve(), regs=regs, mem=mem, flag=args.flag)


if __name__ == "__main__":
    main()

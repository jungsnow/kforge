import pytest

from kforge.roofline.marks import Mark, MarkError, find, parse_marks

SRC = """\
void k2() {
  // @role band
  // @stage args
  a = load_args();
  // @end
  // @loop tile
  for (;;) {
    // @stage weights cold
    w = ntload(p);
    // @end
  }
  // @end
  // @end
}
static inline u32x4 ntload(const uint8_t* p) {
  // @stage helper-load hot
  return __builtin_nontemporal_load(p);
  // @end
}
"""


def test_parse():
    m = parse_marks("kernel.cu", SRC)
    assert Mark("stage", "weights", "kernel.cu", 8, 10, "cold") in m
    assert Mark("role", "band", "kernel.cu", 2, 13, None) in m
    assert Mark("loop", "tile", "kernel.cu", 6, 12, None) in m and len(m) == 5


def test_call_site_mark_wins_over_helper_mark():
    m = parse_marks("kernel.cu", SRC)
    assert find([("/node/x/kernel.cu", 9), ("/node/x/kernel.cu", 17)], m, "stage").name == "weights"
    assert find([("/node/x/kernel.cu", 14), ("/node/x/kernel.cu", 17)], m, "stage").name == "helper-load"
    assert find([("/node/x/amd_device_functions.h", 692)], m, "stage") is None
    assert find([("/node/x/kernel.cu", 9)], m, "loop").name == "tile"


def test_innermost_range_of_one_frame_wins():
    m = parse_marks("kernel.cu", "// @stage outer\nx;\n// @stage inner\ny;\n// @end\n// @end\n")
    assert find([("kernel.cu", 4)], m, "stage").name == "inner" and find([("kernel.cu", 2)], m, "stage").name == "outer"


def test_a_mark_in_another_file_does_not_match():
    m = parse_marks("kernel.cu", SRC)
    assert find([("/node/x/other.cu", 9)], m, "stage") is None


@pytest.mark.parametrize("src, where", [                  # Review Focus 4
    ("// @end\n", "kernel.cu:1: "), ("// @stage a\nx;\n", "kernel.cu:1: "),
    ("// @stage two words more\n// @end\n", "kernel.cu:1: "), ("// @stage a tepid\n// @end\n", "kernel.cu:1: "),
    ("x;\n// @stage Bad_Name\n// @end\n", "kernel.cu:2: "), ("// @role r cold\n// @end\n", "kernel.cu:1: "),
    ("// @stage\n// @end\n", "kernel.cu:1: ")])
def test_broken_marks_name_file_and_line(src, where):
    with pytest.raises(MarkError) as e:
        parse_marks("kernel.cu", src)
    assert str(e.value).startswith(where)

from app.domain.text import clean_whitespace, html_to_text, truncate


def test_html_to_text_keeps_blocks_and_bullets_and_drops_scripts():
    html = (
        "<h2>About</h2><p>We build&nbsp;<b>agents</b>.</p><ul><li>Python</li><li>LLMs</li></ul>"
        "<script>alert(1)</script><style>p{}</style><p>Apply</p>"
    )

    assert html_to_text(html) == "About\n\nWe build agents.\n\n- Python\n- LLMs\n\nApply"


def test_html_to_text_unescapes_greenhouse_double_encoded_content():
    escaped = "&lt;p&gt;Salary: &amp;euro;60k&lt;/p&gt;&lt;br&gt;Remote"

    assert html_to_text(escaped, escaped=True) == "Salary: €60k\n\nRemote"


def test_unbalanced_skip_tags_do_not_go_negative():
    assert html_to_text("</script>visible") == "visible"


def test_clean_whitespace_collapses_spaces_and_blank_lines():
    assert clean_whitespace("  a \t b c \r\n\n\n\n d  ") == "a b c\n\nd"


def test_truncate_short_text_is_untouched():
    assert truncate("short", 10) == ("short", False)


def test_truncate_cuts_on_a_word_boundary():
    assert truncate("alpha beta gamma delta", 14) == ("alpha beta", True)


def test_truncate_hard_cuts_when_no_boundary_is_close():
    assert truncate("abcdefghijklmnop qr", 10) == ("abcdefghij", True)

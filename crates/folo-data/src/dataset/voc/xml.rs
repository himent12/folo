//! Minimal, strict, zero-dependency XML parser for Pascal VOC annotation files.

use std::borrow::Cow;

const MAX_DEPTH: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Element<'a> {
    pub name: &'a str,
    pub text: Cow<'a, str>,
    pub children: Vec<Element<'a>>,
}

impl<'a> Element<'a> {
    pub fn child(&self, name: &str) -> Option<&Element<'a>> {
        self.children.iter().find(|c| c.name == name)
    }
    pub fn child_text(&self, name: &str) -> Option<&str> {
        self.child(name).map(|c| c.text.trim())
    }
    pub fn children_named<'b>(&'b self, name: &'b str) -> impl Iterator<Item = &'b Element<'a>> {
        self.children.iter().filter(move |c| c.name == name)
    }
}

/// Parses one XML document into its root [`Element`].
pub(crate) fn parse_document(input: &str) -> Result<Element<'_>, String> {
    let mut p = Parser::new(super::super::labels::strip_bom(input));
    p.skip_misc(true)?;
    if p.is_eof() {
        return Err(p.err("empty XML document"));
    }
    if p.peek() != Some(b'<') {
        return Err(p.err("expected root element '<'"));
    }
    let root = p.parse_element(0)?;
    p.skip_misc(false)?;
    if !p.is_eof() {
        return Err(p.err("unexpected trailing content after root element"));
    }
    Ok(root)
}

/// Escapes `text` for safe inclusion as XML element text content.
pub(crate) fn escape_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            c => out.push(c),
        }
    }
    out
}

fn decode_char_ref(
    num: &str,
    digits: &str,
    radix: u32,
    kind: &str,
    line: impl Fn() -> usize,
) -> Result<char, String> {
    let valid_digit = |b: u8| if radix == 16 { b.is_ascii_hexdigit() } else { b.is_ascii_digit() };
    let invalid = || format!("line {}: invalid {kind} character reference '&{num};'", line());
    if digits.is_empty() || !digits.bytes().all(valid_digit) {
        return Err(invalid());
    }
    let code = u32::from_str_radix(digits, radix).map_err(|_| invalid())?;
    valid_xml_char(code).ok_or_else(|| format!("line {}: invalid XML code point '&{num};'", line()))
}

/// Decodes XML character entities (`&amp;`, `&lt;`, `&gt;`, `&quot;`, `&apos;`, `&#...;`, `&#x...;`).
/// `line_at` gives the line of a position in `raw`. Only messages need it.
pub(crate) fn decode_entities(raw: &str, line_at: impl Fn(usize) -> usize) -> Result<Cow<'_, str>, String> {
    if !raw.contains('&') {
        return Ok(Cow::Borrowed(raw));
    }
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(amp) = rest.find('&') {
        let line = || line_at(raw.len() - rest.len() + amp);
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        let Some(semi) = after.find(';') else {
            return Err(format!("line {}: unterminated XML entity starting with '&'", line()));
        };
        let entity = &after[..semi];
        let ch = match entity {
            "amp" => '&',
            "lt" => '<',
            "gt" => '>',
            "quot" => '"',
            "apos" => '\'',
            num if let Some(hex) = num.strip_prefix("#x").or_else(|| num.strip_prefix("#X")) => {
                decode_char_ref(num, hex, 16, "hex", line)?
            }
            num if let Some(dec) = num.strip_prefix('#') => decode_char_ref(num, dec, 10, "numeric", line)?,
            other => return Err(format!("line {}: unknown XML entity '&{other};'", line())),
        };
        out.push(ch);
        rest = &after[semi + 1..];
    }
    out.push_str(rest);
    Ok(Cow::Owned(out))
}

/// Validates a Unicode scalar value against XML 1.0 `Char`.
pub(crate) fn valid_xml_char(code: u32) -> Option<char> {
    matches!(code, 0x9 | 0xA | 0xD | 0x20..=0xD7FF | 0xE000..=0xFFFD | 0x10000..=0x10FFFF)
        .then(|| char::from_u32(code))
        .flatten()
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, bytes: src.as_bytes(), pos: 0 }
    }
    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }
    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }
    fn starts_with(&self, s: &str) -> bool {
        self.rest().starts_with(s)
    }
    fn err(&self, msg: impl std::fmt::Display) -> String {
        format!("line {}: {msg}", self.line_at(self.pos))
    }
    /// The 1-based line of a byte position. Only messages need it, so lines are not counted while parsing.
    fn line_at(&self, pos: usize) -> usize {
        1 + self.bytes[..pos].iter().filter(|&&b| b == b'\n').count()
    }

    fn expect_byte<M: std::fmt::Display>(&mut self, want: u8, msg: impl FnOnce() -> M) -> Result<(), String> {
        if self.peek() != Some(want) {
            return Err(self.err(msg()));
        }
        self.pos += 1;
        Ok(())
    }

    fn skip_ws(&mut self) {
        while self.peek().is_some_and(|b| b.is_ascii_whitespace()) {
            self.pos += 1;
        }
    }

    fn skip_misc(&mut self, allow_doctype: bool) -> Result<(), String> {
        loop {
            self.skip_ws();
            if self.starts_with("<?") {
                self.skip_pi()?;
            } else if self.starts_with("<!--") {
                self.skip_comment()?;
            } else if allow_doctype && self.starts_with("<!DOCTYPE") {
                self.skip_doctype()?;
            } else {
                return Ok(());
            }
        }
    }

    /// Skips `prefix_len` bytes and takes the text up to `delim`. Also returns where the prefix started.
    fn take_until(
        &mut self,
        prefix_len: usize,
        delim: &str,
        unclosed: &str,
    ) -> Result<(&'a str, usize), String> {
        let start = self.pos;
        self.pos += prefix_len;
        let Some(end) = self.rest().find(delim) else {
            return Err(format!("line {}: {unclosed}", self.line_at(start)));
        };
        let chunk = &self.rest()[..end];
        self.pos += end + delim.len();
        Ok((chunk, start))
    }

    fn skip_pi(&mut self) -> Result<(), String> {
        self.take_until(2, "?>", "unclosed processing instruction '<?'")?;
        Ok(())
    }

    fn skip_comment(&mut self) -> Result<(), String> {
        let (chunk, start) = self.take_until(4, "-->", "unclosed XML comment '<!--'")?;
        if chunk.contains("--") {
            return Err(format!("line {}: '--' is not permitted inside an XML comment", self.line_at(start)));
        }
        Ok(())
    }

    fn skip_doctype(&mut self) -> Result<(), String> {
        let start = self.pos;
        self.pos += "<!DOCTYPE".len();
        let (mut bracket_depth, mut quote) = (0usize, None::<u8>);
        while let Some(b) = self.peek() {
            self.pos += 1;
            if let Some(q) = quote {
                if b == q {
                    quote = None;
                }
                continue;
            }
            match b {
                b'"' | b'\'' => quote = Some(b),
                b'[' => bracket_depth += 1,
                b']' => bracket_depth = bracket_depth.saturating_sub(1),
                b'>' if bracket_depth == 0 => return Ok(()),
                _ => {}
            }
        }
        Err(format!("line {}: unclosed <!DOCTYPE declaration", self.line_at(start)))
    }

    fn parse_name(&mut self) -> Result<&'a str, String> {
        let start = self.pos;
        let Some(first) = self.rest().chars().next() else {
            return Err(self.err("unexpected end of XML while reading tag name"));
        };
        if !is_name_start(first) {
            return Err(self.err(format!("invalid XML name starting with {first:?}")));
        }
        self.pos += first.len_utf8();
        while let Some(ch) = self.rest().chars().next() {
            if is_name_char(ch) {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
        Ok(&self.src[start..self.pos])
    }

    fn skip_attributes(&mut self) -> Result<(), String> {
        loop {
            let had_ws = self.peek().is_some_and(|b| b.is_ascii_whitespace());
            self.skip_ws();
            match self.peek() {
                Some(b'>' | b'/') => return Ok(()),
                None => return Err(self.err("unclosed start tag")),
                Some(_) if !had_ws => {
                    return Err(self.err("expected whitespace before attribute in start tag"));
                }
                Some(_) => {
                    let _ = self.parse_name()?;
                    self.skip_ws();
                    self.expect_byte(b'=', || "expected '=' after attribute name")?;
                    self.skip_ws();
                    let Some(q @ (b'"' | b'\'')) = self.peek() else {
                        return Err(self.err("expected quoted attribute value"));
                    };
                    let (raw_val, val_start) =
                        self.take_until(1, if q == b'"' { "\"" } else { "'" }, "unclosed attribute value")?;
                    if raw_val.contains('<') {
                        let line = self.line_at(val_start);
                        return Err(format!("line {line}: unescaped '<' inside attribute value"));
                    }
                    let _ = decode_entities(raw_val, |at| self.line_at(val_start + 1 + at))?;
                }
            }
        }
    }

    fn parse_element(&mut self, depth: usize) -> Result<Element<'a>, String> {
        if depth >= MAX_DEPTH {
            return Err(self.err(format!("XML nesting exceeds maximum depth of {MAX_DEPTH}")));
        }
        let open = self.pos;
        debug_assert_eq!(self.peek(), Some(b'<'));
        self.pos += 1;
        let name = self.parse_name()?;
        self.skip_attributes()?;
        if self.starts_with("/>") {
            self.pos += 2;
            return Ok(Element { name, text: Cow::default(), children: Vec::new() });
        }
        self.expect_byte(b'>', || format!("expected '>' to close start tag <{name}>"))?;

        let (mut text, mut children) = (Cow::default(), Vec::new());
        loop {
            if self.is_eof() {
                return Err(format!("line {}: unclosed tag <{name}>", self.line_at(open)));
            }
            if self.starts_with("</") {
                self.pos += 2;
                let close_name = self.parse_name()?;
                self.skip_ws();
                self.expect_byte(b'>', || format!("expected '>' in closing tag </{close_name}>"))?;
                if close_name != name {
                    return Err(self.err(format!(
                        "mismatched closing tag </{close_name}>, expected </{name}> (opened on line {})",
                        self.line_at(open)
                    )));
                }
                return Ok(Element { name, text, children });
            } else if self.starts_with("<!--") {
                self.skip_comment()?;
            } else if self.starts_with("<![CDATA[") {
                let (chunk, _) = self.take_until("<![CDATA[".len(), "]]>", "unclosed <![CDATA[ section")?;
                push_text(&mut text, Cow::Borrowed(chunk));
            } else if self.starts_with("<?") {
                self.skip_pi()?;
            } else if self.peek() == Some(b'<') {
                children.push(self.parse_element(depth + 1)?);
            } else {
                let start = self.pos;
                let end = self.rest().find('<').unwrap_or(self.rest().len());
                self.pos += end;
                let raw = &self.src[start..self.pos];
                if raw.contains("]]>") {
                    let line = self.line_at(start);
                    return Err(format!("line {line}: ']]>' is not allowed in element text"));
                }
                push_text(&mut text, decode_entities(raw, |at| self.line_at(start + at))?);
            }
        }
    }
}

/// `text += more`, borrowing for as long as there is one piece.
fn push_text<'a>(text: &mut Cow<'a, str>, more: Cow<'a, str>) {
    if text.is_empty() {
        *text = more;
    } else {
        text.to_mut().push_str(&more);
    }
}

fn is_name_start(c: char) -> bool {
    c.is_alphabetic() || c == '_' || c == ':'
}
fn is_name_char(c: char) -> bool {
    is_name_start(c) || c.is_ascii_digit() || matches!(c, '-' | '.')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_escapes_decodes_and_rejects_malformed_xml() {
        let xml = "\u{feff}<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!-- sample comment -->\n\
            <annotation verified=\"yes\">\n<filename>cat &amp; dog &#x23;1.jpg</filename>\n\
            <size><width>640</width><height>480</height><depth>3</depth></size>\n<segmented/>\n\
            <object><name><![CDATA[a < b & c]]></name><difficult>0</difficult>\n\
            <bndbox><xmin>10</xmin><ymin>20</ymin><xmax>110</xmax><ymax>220</ymax></bndbox></object>\n</annotation>\n";
        let root = parse_document(xml).unwrap();
        assert_eq!((root.name, root.child_text("filename")), ("annotation", Some("cat & dog #1.jpg")));
        let obj = root.child("object").unwrap();
        assert_eq!(
            (obj.child_text("name"), obj.child("bndbox").unwrap().child_text("xmax")),
            (Some("a < b & c"), Some("110"))
        );

        // Counting lines takes a pass over the document, so only errors may ask for them.
        let no_line = |_| unreachable!();
        assert_eq!(decode_entities("&lt;&gt;&amp;&quot;&apos;&#65;&#x42;", no_line).unwrap(), "<>&\"'AB");
        assert_eq!(escape_text("a < b & \"c\" 'd' > e"), "a &lt; b &amp; &quot;c&quot; &apos;d&apos; &gt; e");
        assert!(decode_entities("&unknown;", |_| 3).unwrap_err().contains("line 3"));
        assert!(decode_entities("&amp", |_| 2).unwrap_err().contains("line 2"));
        for bad in ["&#0;", "&#+65;", "&#x+41;"] {
            assert!(decode_entities(bad, |_| 1).is_err(), "{bad}");
        }
        for (doc, needle) in [
            ("", "empty"),
            ("<annotation>\n<xmin>1</xmax>\n</annotation>", "mismatched"),
            ("<annotation><object></annotation>", "mismatched"),
            ("<annotation><size>", "unclosed"),
            ("<annotation><!-- unclosed", "unclosed XML comment"),
            ("<annotation/> trailing", "trailing"),
            (
                "<annotation>\n<name>a &amp;\n\n&bad;</name></annotation>",
                "line 4: unknown XML entity '&bad;'",
            ),
            ("<annotation\n a='1\n&#xZ;'/>", "line 3: invalid hex character reference '&#xZ;'"),
            ("<annotation a='&amp;\n&'>;</annotation>", "line 2: unterminated XML entity"),
        ] {
            assert!(parse_document(doc).unwrap_err().contains(needle), "{doc}");
        }
    }
}

//! Minimal, strict, zero-dependency XML parser for Pascal VOC annotation files.

const MAX_DEPTH: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Element {
    pub name: String,
    pub text: String,
    pub children: Vec<Element>,
}

impl Element {
    pub fn child(&self, name: &str) -> Option<&Element> {
        self.children.iter().find(|c| c.name == name)
    }
    pub fn child_text(&self, name: &str) -> Option<&str> {
        self.child(name).map(|c| c.text.trim())
    }
    pub fn children_named<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a Element> {
        self.children.iter().filter(move |c| c.name == name)
    }
}

/// Parses one XML document into its root [`Element`].
pub(crate) fn parse_document(input: &str) -> Result<Element, String> {
    let mut p = Parser::new(input.strip_prefix('\u{feff}').unwrap_or(input));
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

fn decode_char_ref(num: &str, digits: &str, radix: u32, kind: &str, line: usize) -> Result<char, String> {
    let valid_digit = |b: u8| if radix == 16 { b.is_ascii_hexdigit() } else { b.is_ascii_digit() };
    if digits.is_empty() || !digits.bytes().all(valid_digit) {
        return Err(format!("line {line}: invalid {kind} character reference '&{num};'"));
    }
    let code = u32::from_str_radix(digits, radix)
        .map_err(|_| format!("line {line}: invalid {kind} character reference '&{num};'"))?;
    valid_xml_char(code).ok_or_else(|| format!("line {line}: invalid XML code point '&{num};'"))
}

/// Decodes XML character entities (`&amp;`, `&lt;`, `&gt;`, `&quot;`, `&apos;`, `&#...;`, `&#x...;`).
pub(crate) fn decode_entities(raw: &str, line: usize) -> Result<String, String> {
    if !raw.contains('&') {
        return Ok(raw.to_string());
    }
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    let mut cur_line = line;
    while let Some(amp) = rest.find('&') {
        let prefix = &rest[..amp];
        cur_line += prefix.bytes().filter(|&b| b == b'\n').count();
        out.push_str(prefix);
        let after = &rest[amp + 1..];
        let Some(semi) = after.find(';') else {
            return Err(format!("line {cur_line}: unterminated XML entity starting with '&'"));
        };
        let entity = &after[..semi];
        let ch = match entity {
            "amp" => '&',
            "lt" => '<',
            "gt" => '>',
            "quot" => '"',
            "apos" => '\'',
            num if let Some(hex) = num.strip_prefix("#x").or_else(|| num.strip_prefix("#X")) => {
                decode_char_ref(num, hex, 16, "hex", cur_line)?
            }
            num if let Some(dec) = num.strip_prefix('#') => {
                decode_char_ref(num, dec, 10, "numeric", cur_line)?
            }
            other => return Err(format!("line {cur_line}: unknown XML entity '&{other};'")),
        };
        out.push(ch);
        rest = &after[semi + 1..];
    }
    out.push_str(rest);
    Ok(out)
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
    line: usize,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, bytes: src.as_bytes(), pos: 0, line: 1 }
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
        format!("line {}: {msg}", self.line)
    }

    fn advance(&mut self, n: usize) {
        self.line += self.bytes[self.pos..self.pos + n].iter().filter(|&&b| b == b'\n').count();
        self.pos += n;
    }

    fn skip_ws(&mut self) {
        while self.peek().is_some_and(|b| b.is_ascii_whitespace()) {
            self.advance(1);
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

    fn take_until(
        &mut self,
        prefix_len: usize,
        delim: &str,
        unclosed: &str,
    ) -> Result<(&'a str, usize), String> {
        let start_line = self.line;
        self.advance(prefix_len);
        let Some(end) = self.rest().find(delim) else {
            return Err(format!("line {start_line}: {unclosed}"));
        };
        let chunk = &self.rest()[..end];
        self.advance(end + delim.len());
        Ok((chunk, start_line))
    }

    fn skip_pi(&mut self) -> Result<(), String> {
        self.take_until(2, "?>", "unclosed processing instruction '<?'")?;
        Ok(())
    }

    fn skip_comment(&mut self) -> Result<(), String> {
        let (chunk, start_line) = self.take_until(4, "-->", "unclosed XML comment '<!--'")?;
        if chunk.contains("--") {
            return Err(format!("line {start_line}: '--' is not permitted inside an XML comment"));
        }
        Ok(())
    }

    fn skip_doctype(&mut self) -> Result<(), String> {
        let start_line = self.line;
        self.advance("<!DOCTYPE".len());
        let (mut bracket_depth, mut quote) = (0usize, None::<u8>);
        while let Some(b) = self.peek() {
            self.advance(1);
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
        Err(format!("line {start_line}: unclosed <!DOCTYPE declaration"))
    }

    fn parse_name(&mut self) -> Result<&'a str, String> {
        let start = self.pos;
        let Some(first) = self.rest().chars().next() else {
            return Err(self.err("unexpected end of XML while reading tag name"));
        };
        if !is_name_start(first) {
            return Err(self.err(format!("invalid XML name starting with {first:?}")));
        }
        self.advance(first.len_utf8());
        while let Some(ch) = self.rest().chars().next() {
            if is_name_char(ch) {
                self.advance(ch.len_utf8());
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
                    if self.peek() != Some(b'=') {
                        return Err(self.err("expected '=' after attribute name"));
                    }
                    self.advance(1);
                    self.skip_ws();
                    let Some(q @ (b'"' | b'\'')) = self.peek() else {
                        return Err(self.err("expected quoted attribute value"));
                    };
                    let val_line = self.line;
                    self.advance(1);
                    let start = self.pos;
                    let Some(end) = self.rest().find(q as char) else {
                        return Err(format!("line {val_line}: unclosed attribute value"));
                    };
                    self.advance(end);
                    let raw_val = &self.src[start..self.pos];
                    if raw_val.contains('<') {
                        return Err(format!("line {val_line}: unescaped '<' inside attribute value"));
                    }
                    let _ = decode_entities(raw_val, val_line)?;
                    self.advance(1);
                }
            }
        }
    }

    fn parse_element(&mut self, depth: usize) -> Result<Element, String> {
        if depth >= MAX_DEPTH {
            return Err(self.err(format!("XML nesting exceeds maximum depth of {MAX_DEPTH}")));
        }
        let open_line = self.line;
        debug_assert_eq!(self.peek(), Some(b'<'));
        self.advance(1);
        let name = self.parse_name()?.to_string();
        self.skip_attributes()?;
        if self.starts_with("/>") {
            self.advance(2);
            return Ok(Element { name, text: String::new(), children: Vec::new() });
        }
        if self.peek() != Some(b'>') {
            return Err(self.err(format!("expected '>' to close start tag <{name}>")));
        }
        self.advance(1);

        let (mut text, mut children) = (String::new(), Vec::new());
        loop {
            if self.is_eof() {
                return Err(format!("line {open_line}: unclosed tag <{name}>"));
            }
            if self.starts_with("</") {
                self.advance(2);
                let close_name = self.parse_name()?;
                self.skip_ws();
                if self.peek() != Some(b'>') {
                    return Err(self.err(format!("expected '>' in closing tag </{close_name}>")));
                }
                self.advance(1);
                if close_name != name {
                    return Err(self.err(format!(
                        "mismatched closing tag </{close_name}>, expected </{name}> (opened on line {open_line})"
                    )));
                }
                return Ok(Element { name, text, children });
            } else if self.starts_with("<!--") {
                self.skip_comment()?;
            } else if self.starts_with("<![CDATA[") {
                let (chunk, _) = self.take_until("<![CDATA[".len(), "]]>", "unclosed <![CDATA[ section")?;
                text.push_str(chunk);
            } else if self.starts_with("<?") {
                self.skip_pi()?;
            } else if self.peek() == Some(b'<') {
                children.push(self.parse_element(depth + 1)?);
            } else {
                let chunk_line = self.line;
                let start = self.pos;
                let end = self.rest().find('<').unwrap_or(self.rest().len());
                self.advance(end);
                let raw = &self.src[start..self.pos];
                if raw.contains("]]>") {
                    return Err(format!("line {chunk_line}: ']]>' is not allowed in element text"));
                }
                text.push_str(&decode_entities(raw, chunk_line)?);
            }
        }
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
    fn parses_voc_xml_with_entities_cdata_comments_and_bom() {
        let xml = "\u{feff}<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!-- sample comment -->\n\
            <annotation verified=\"yes\">\n<filename>cat &amp; dog &#x23;1.jpg</filename>\n\
            <size><width>640</width><height>480</height><depth>3</depth></size>\n<segmented/>\n\
            <object><name><![CDATA[a < b & c]]></name><difficult>0</difficult>\n\
            <bndbox><xmin>10</xmin><ymin>20</ymin><xmax>110</xmax><ymax>220</ymax></bndbox></object>\n</annotation>\n";
        let root = parse_document(xml).unwrap();
        assert_eq!(root.name, "annotation");
        assert_eq!(root.child_text("filename"), Some("cat & dog #1.jpg"));
        let obj = root.child("object").unwrap();
        assert_eq!(obj.child_text("name"), Some("a < b & c"));
        assert_eq!(obj.child("bndbox").unwrap().child_text("xmax"), Some("110"));
    }

    #[test]
    fn entity_decoding_and_escaping() {
        assert_eq!(decode_entities("&lt;&gt;&amp;&quot;&apos;&#65;&#x42;", 1).unwrap(), "<>&\"'AB");
        assert_eq!(escape_text("a < b & \"c\" 'd' > e"), "a &lt; b &amp; &quot;c&quot; &apos;d&apos; &gt; e");
        assert!(decode_entities("&unknown;", 3).unwrap_err().contains("line 3"));
        for bad in ["&#0;", "&#+65;", "&#x+41;"] {
            assert!(decode_entities(bad, 1).is_err(), "{bad}");
        }
        assert!(decode_entities("&amp", 2).unwrap_err().contains("line 2"));
    }

    #[test]
    fn rejects_malformed_xml_with_clear_line_numbers() {
        for (doc, needle) in [
            ("", "empty"),
            ("<annotation>\n<xmin>1</xmax>\n</annotation>", "mismatched"),
            ("<annotation><object></annotation>", "mismatched"),
            ("<annotation><size>", "unclosed"),
            ("<annotation><!-- unclosed", "unclosed XML comment"),
            ("<annotation/> trailing", "trailing"),
        ] {
            assert!(parse_document(doc).unwrap_err().contains(needle), "{doc}");
        }
    }
}

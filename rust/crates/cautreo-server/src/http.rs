//! Tiny HTTP/1.1 request reader and response writer (std only, `Connection: close`).
use std::io::{Read, Write};

#[derive(Debug)]
pub struct Request {
    pub method: String,
    /// Path without the query string.
    pub path: String,
    /// Raw query string (after `?`, without fragment); empty when absent.
    pub query: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// Why a request could not be read; each maps to an HTTP status.
#[derive(Debug, PartialEq, Eq)]
pub enum ReadError {
    /// Client closed or timed out before sending anything useful: no response.
    Closed,
    BadRequest(&'static str),
    HeaderTooLarge,
    BodyTooLarge,
    NotImplemented(&'static str),
}

impl ReadError {
    pub fn status(&self) -> Option<(u16, &'static str)> {
        match self {
            ReadError::Closed => None,
            ReadError::BadRequest(m) => Some((400, m)),
            ReadError::HeaderTooLarge => Some((431, "request header too large")),
            ReadError::BodyTooLarge => Some((413, "request body too large")),
            ReadError::NotImplemented(m) => Some((501, m)),
        }
    }
}

pub fn read_request<R: Read>(
    r: &mut R,
    max_header: usize,
    max_body: usize,
) -> Result<Request, ReadError> {
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 2048];
    let head_end = loop {
        if let Some(p) = find(&buf, b"\r\n\r\n") {
            break p;
        }
        if buf.len() > max_header {
            return Err(ReadError::HeaderTooLarge);
        }
        let n = r.read(&mut chunk).map_err(|_| ReadError::Closed)?;
        if n == 0 {
            return Err(if buf.is_empty() {
                ReadError::Closed
            } else {
                ReadError::BadRequest("incomplete request")
            });
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    if head_end > max_header {
        return Err(ReadError::HeaderTooLarge);
    }
    let head = std::str::from_utf8(&buf[..head_end])
        .map_err(|_| ReadError::BadRequest("header is not valid UTF-8"))?;
    let mut lines = head.split("\r\n");
    let start = lines.next().unwrap_or("");
    let mut parts = start.split(' ');
    let (method, target, version) = match (parts.next(), parts.next(), parts.next(), parts.next()) {
        (Some(m), Some(t), Some(v), None) if !m.is_empty() && !t.is_empty() => (m, t, v),
        _ => return Err(ReadError::BadRequest("malformed request line")),
    };
    if !version.starts_with("HTTP/1.") {
        return Err(ReadError::BadRequest("unsupported HTTP version"));
    }
    let mut headers = Vec::new();
    for line in lines {
        let (k, v) = line
            .split_once(':')
            .ok_or(ReadError::BadRequest("malformed header line"))?;
        if k.is_empty() || k.contains(' ') {
            return Err(ReadError::BadRequest("malformed header name"));
        }
        headers.push((k.to_string(), v.trim().to_string()));
    }
    let no_frag = target.split('#').next().unwrap_or("");
    let (path, query) = no_frag.split_once('?').unwrap_or((no_frag, ""));
    let (path, query) = (path.to_string(), query.to_string());
    let mut req = Request {
        method: method.to_string(),
        path,
        query,
        headers,
        body: Vec::new(),
    };
    if req.header("transfer-encoding").is_some() {
        return Err(ReadError::NotImplemented(
            "chunked request bodies are not supported; send Content-Length",
        ));
    }
    let len = match req.header("content-length") {
        None => 0usize,
        Some(v) => v
            .parse::<usize>()
            .map_err(|_| ReadError::BadRequest("invalid Content-Length"))?,
    };
    if len > max_body {
        return Err(ReadError::BodyTooLarge);
    }
    let mut body: Vec<u8> = buf[head_end + 4..].to_vec();
    if body.len() > len {
        body.truncate(len);
    }
    while body.len() < len {
        let want = (len - body.len()).min(chunk.len());
        let n = r
            .read(&mut chunk[..want])
            .map_err(|_| ReadError::BadRequest("body read failed"))?;
        if n == 0 {
            return Err(ReadError::BadRequest("body shorter than Content-Length"));
        }
        body.extend_from_slice(&chunk[..n]);
    }
    req.body = body;
    Ok(req)
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

pub fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "Unknown",
    }
}

pub fn write_response<W: Write>(
    w: &mut W,
    status: u16,
    content_type: &str,
    extra: &[(&str, &str)],
    body: &[u8],
) -> std::io::Result<()> {
    let mut head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n",
        reason(status),
        body.len()
    );
    for (k, v) in extra {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    w.write_all(head.as_bytes())?;
    w.write_all(body)?;
    w.flush()
}

/// Headers for a streamed (Server-Sent Events) response framed by connection close.
pub fn write_sse_head<W: Write>(w: &mut W) -> std::io::Result<()> {
    w.write_all(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
    )?;
    w.flush()
}

pub fn write_sse_data<W: Write>(w: &mut W, data: &str) -> std::io::Result<()> {
    w.write_all(format!("data: {data}\n\n").as_bytes())?;
    w.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rd(raw: &[u8], mh: usize, mb: usize) -> Result<Request, ReadError> {
        read_request(&mut &raw[..], mh, mb)
    }

    #[test]
    fn parses_get_and_post() {
        let r = rd(b"GET /health?x=1 HTTP/1.1\r\nHost: a\r\n\r\n", 1024, 1024).unwrap();
        assert_eq!((r.method.as_str(), r.path.as_str()), ("GET", "/health"));
        assert_eq!(r.query, "x=1");
        let r = rd(
            b"POST /x HTTP/1.1\r\nContent-Length: 3\r\n\r\nabcdef",
            1024,
            1024,
        )
        .unwrap();
        assert_eq!(r.body, b"abc");
        assert_eq!(r.header("content-length"), Some("3"));
    }

    #[test]
    fn rejects_bad_input() {
        assert_eq!(rd(b"", 1024, 10).unwrap_err(), ReadError::Closed);
        assert!(matches!(
            rd(b"GARBAGE\r\n\r\n", 1024, 10),
            Err(ReadError::BadRequest(_))
        ));
        assert!(matches!(
            rd(b"GET / HTTP/1.1\r\nbadheader\r\n\r\n", 1024, 10),
            Err(ReadError::BadRequest(_))
        ));
        assert_eq!(
            rd(b"POST / HTTP/1.1\r\nContent-Length: 99\r\n\r\n", 1024, 10).unwrap_err(),
            ReadError::BodyTooLarge
        );
        assert!(matches!(
            rd(b"POST / HTTP/1.1\r\nContent-Length: 5\r\n\r\nab", 1024, 10),
            Err(ReadError::BadRequest(_))
        ));
        let big = format!("GET / HTTP/1.1\r\nX: {}\r\n\r\n", "a".repeat(5000));
        assert_eq!(
            rd(big.as_bytes(), 1024, 10).unwrap_err(),
            ReadError::HeaderTooLarge
        );
        assert!(matches!(
            rd(
                b"POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n",
                1024,
                10
            ),
            Err(ReadError::NotImplemented(_))
        ));
    }
}

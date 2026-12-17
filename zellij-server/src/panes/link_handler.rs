use std::collections::{HashMap, VecDeque};

use super::LinkAnchor;

const TERMINATOR: &str = "\u{1b}\\";
const DEFAULT_MAX_LINKS: usize = 4096;

#[derive(Debug, Clone)]
pub struct LinkHandler {
    links: HashMap<u16, Link>,
    osc8_to_index: HashMap<(Option<String>, String), u16>,
    auto_url_to_index: HashMap<String, u16>,
    insertion_order: VecDeque<u16>,
    link_index: u16,
    max_links: usize,
}
#[derive(Debug, Clone)]
pub struct Link {
    pub id: Option<String>,
    pub uri: String,
}

impl LinkHandler {
    pub fn new() -> Self {
        Self::with_max_links(DEFAULT_MAX_LINKS)
    }

    pub fn with_max_links(max_links: usize) -> Self {
        // Cap strictly below u16::MAX so allocating a fresh slot always finds an unused index.
        let clamped = max_links.clamp(1, (u16::MAX as usize) - 1);
        Self {
            links: HashMap::new(),
            osc8_to_index: HashMap::new(),
            auto_url_to_index: HashMap::new(),
            insertion_order: VecDeque::new(),
            link_index: 0,
            max_links: clamped,
        }
    }

    fn evict_if_full(&mut self) {
        while self.links.len() >= self.max_links {
            let Some(oldest_index) = self.insertion_order.pop_front() else {
                break;
            };
            if let Some(removed) = self.links.remove(&oldest_index) {
                if self.auto_url_to_index.get(&removed.uri) == Some(&oldest_index) {
                    self.auto_url_to_index.remove(&removed.uri);
                }
                let osc8_key = (removed.id, removed.uri);
                if self.osc8_to_index.get(&osc8_key) == Some(&oldest_index) {
                    self.osc8_to_index.remove(&osc8_key);
                }
            }
        }
    }

    fn allocate_index(&mut self) -> u16 {
        self.evict_if_full();
        let mut candidate = self.link_index;
        while self.links.contains_key(&candidate) {
            candidate = candidate.wrapping_add(1);
        }
        self.link_index = candidate.wrapping_add(1);
        candidate
    }

    pub fn dispatch_osc8(&mut self, params: &[&[u8]]) -> Option<LinkAnchor> {
        let (link_params, uri) = (params[1], params[2]);
        log::debug!(
            "dispatching osc8, params: {:?}, uri: {:?}",
            std::str::from_utf8(link_params),
            std::str::from_utf8(uri)
        );

        if !uri.is_empty() {
            // save the link, and the id if present to hashmap
            String::from_utf8(uri.to_vec()).ok().map(|uri| {
                let id = link_params
                    .split(|&b| b == b':')
                    .find(|kv| kv.starts_with(b"id="))
                    .and_then(|kv| String::from_utf8(kv[3..].to_vec()).ok());
                let key = (id.clone(), uri.clone());
                if let Some(&existing_index) = self.osc8_to_index.get(&key) {
                    if self.links.contains_key(&existing_index) {
                        return LinkAnchor::Start(existing_index);
                    }
                }
                let index = self.allocate_index();
                self.links.insert(index, Link { id, uri });
                self.osc8_to_index.insert(key, index);
                self.insertion_order.push_back(index);
                LinkAnchor::Start(index)
            })
        } else {
            // there is no link, so consider it a link end
            Some(LinkAnchor::End)
        }
    }

    pub fn new_link_from_url(&mut self, url: String) -> LinkAnchor {
        if let Some(&existing_index) = self.auto_url_to_index.get(&url) {
            if self.links.contains_key(&existing_index) {
                return LinkAnchor::Start(existing_index);
            }
        }
        let index = self.allocate_index();
        self.auto_url_to_index.insert(url.clone(), index);
        self.links.insert(
            index,
            Link {
                id: Some(index.to_string()),
                uri: url,
            },
        );
        self.insertion_order.push_back(index);
        LinkAnchor::Start(index)
    }

    pub fn uri(&self, link_anchor: Option<LinkAnchor>) -> Option<&str> {
        match link_anchor {
            Some(LinkAnchor::Start(index)) => self.links.get(&index).map(|link| link.uri.as_str()),
            _ => None,
        }
    }

    pub fn output_osc8(&self, link_anchor: Option<LinkAnchor>) -> Option<String> {
        link_anchor.and_then(|link| match link {
            LinkAnchor::Start(index) => {
                let link = self.links.get(&index);

                let output = link.map(|link| {
                    let id = link
                        .id
                        .as_ref()
                        .map_or("".to_string(), |id| format!("id={}", id));
                    format!("\u{1b}]8;{};{}{}", id, link.uri, TERMINATOR)
                });

                if output.is_none() {
                    log::debug!(
                        "attempted to output osc8 link start, but id: {} was not found!",
                        index
                    );
                }

                output
            },
            LinkAnchor::End => Some(format!("\u{1b}]8;;{}", TERMINATOR)),
        })
    }

    #[cfg(test)]
    pub fn links(&self) -> HashMap<u16, Link> {
        self.links.clone()
    }
}

impl Default for LinkHandler {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_osc8_link_start() {
        let mut link_handler = LinkHandler::default();
        let link_params = "id=test";
        let uri = "http://test.com";
        let params = vec!["8".as_bytes(), link_params.as_bytes(), uri.as_bytes()];

        let anchor = link_handler.dispatch_osc8(&params);

        match anchor {
            Some(LinkAnchor::Start(link_id)) => {
                let link = link_handler.links.get(&link_id).expect("link was not some");
                assert_eq!(link.id, Some("test".to_string()));
                assert_eq!(link.uri, uri);
            },
            _ => panic!("pending link handler was not start"),
        }

        let expected = format!("\u{1b}]8;id=test;http://test.com{}", TERMINATOR);
        assert_eq!(link_handler.output_osc8(anchor).unwrap(), expected);
    }

    #[test]
    fn dispatch_osc8_link_end() {
        let mut link_handler = LinkHandler::default();
        let params: Vec<&[_]> = vec![b"8", b"", b""];

        let anchor = link_handler.dispatch_osc8(&params);

        assert_eq!(anchor, Some(LinkAnchor::End));

        let expected = format!("\u{1b}]8;;{}", TERMINATOR);
        assert_eq!(link_handler.output_osc8(anchor).unwrap(), expected);
    }

    #[test]
    fn return_none_on_missing_link_id() {
        let link_handler = LinkHandler::default();
        let anchor = LinkAnchor::Start(100);
        assert_eq!(link_handler.output_osc8(Some(anchor)), None);
    }

    #[test]
    fn deduplicates_non_consecutive_osc8_and_auto_urls() {
        let mut link_handler = LinkHandler::default();
        let a1 = link_handler.dispatch_osc8(&[b"8", b"id=a", b"https://example.com/a"]);
        let b1 = link_handler.dispatch_osc8(&[b"8", b"id=b", b"https://example.com/b"]);
        let a2 = link_handler.dispatch_osc8(&[b"8", b"id=a", b"https://example.com/a"]);
        assert_eq!(a1, a2);
        assert_ne!(a1, b1);

        let u1 = link_handler.new_link_from_url("https://example.com/auto".to_string());
        let u2 = link_handler.new_link_from_url("https://example.com/other".to_string());
        let u3 = link_handler.new_link_from_url("https://example.com/auto".to_string());
        assert_eq!(u1, u3);
        assert_ne!(u1, u2);
        assert_eq!(link_handler.links().len(), 4);
    }

    #[test]
    fn wraps_past_u16_max_without_panic_and_stays_bounded() {
        let mut link_handler = LinkHandler::with_max_links(128);
        let mut last_anchor = None;
        for i in 0..70_000usize {
            last_anchor = Some(link_handler.new_link_from_url(format!("https://example.com/{i}")));
        }
        assert!(link_handler.links().len() <= 128);
        assert_eq!(
            link_handler.uri(last_anchor),
            Some("https://example.com/69999")
        );
    }
}

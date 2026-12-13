//! Chat templates as a fixed table per model family (no Jinja engine). Owner: WS1.
//!
//! `render` returns the prompt text including the literal BOS / control tokens; the tokenizers
//! match those literally, so do not add BOS a second time. Families:
//! ChatML (Qwen, many fine-tunes), Llama-3, Gemma (no system role: the system text is
//! prepended to the first user turn), Mistral v0.1/v0.2 style `[INST]` (system text is
//! prepended to the first user turn; no tool calls), Phi-3.
//! Limits: text-only turns, no tool-call or multimodal parts, no per-model custom templates.

use crate::{MetaValue, ModelSource};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

impl Message {
    pub fn new(role: Role, content: &str) -> Self {
        Self {
            role,
            content: content.to_string(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatFamily {
    ChatMl,
    Llama3,
    Gemma,
    Mistral,
    Phi,
}

impl ChatFamily {
    /// Guesses the family from `tokenizer.chat_template` markers, then `general.architecture`.
    pub fn detect(src: &dyn ModelSource) -> Option<Self> {
        if let Some(MetaValue::Str(t)) = src.meta("tokenizer.chat_template") {
            for (marker, f) in [
                ("<|im_start|>", Self::ChatMl),
                ("<|start_header_id|>", Self::Llama3),
                ("<start_of_turn>", Self::Gemma),
                ("[INST]", Self::Mistral),
                ("<|assistant|>", Self::Phi),
            ] {
                if t.contains(marker) {
                    return Some(f);
                }
            }
        }
        match src.meta("general.architecture") {
            Some(MetaValue::Str(a)) => match a.as_str() {
                "qwen2" | "qwen3" | "qwen2moe" | "qwen3moe" | "qwen35" | "qwen35moe" => Some(Self::ChatMl),
                "gemma" | "gemma2" | "gemma3" => Some(Self::Gemma),
                "phi3" => Some(Self::Phi),
                _ => None,
            },
            _ => None,
        }
    }

    /// Strings that end an assistant turn (for stop conditions).
    pub fn stop_strings(self) -> &'static [&'static str] {
        match self {
            Self::ChatMl => &["<|im_end|>"],
            Self::Llama3 => &["<|eot_id|>"],
            Self::Gemma => &["<end_of_turn>"],
            Self::Mistral => &["</s>"],
            Self::Phi => &["<|end|>"],
        }
    }

    /// Renders `messages`; with `add_generation_prompt` the text ends where the assistant starts.
    pub fn render(self, messages: &[Message], add_generation_prompt: bool) -> String {
        let mut o = String::new();
        let role = |r: Role| match r {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        };
        match self {
            Self::ChatMl => {
                for m in messages {
                    o += &format!("<|im_start|>{}\n{}<|im_end|>\n", role(m.role), m.content);
                }
                if add_generation_prompt {
                    o += "<|im_start|>assistant\n";
                }
            }
            Self::Llama3 => {
                o += "<|begin_of_text|>";
                for m in messages {
                    o += &format!(
                        "<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>",
                        role(m.role),
                        m.content
                    );
                }
                if add_generation_prompt {
                    o += "<|start_header_id|>assistant<|end_header_id|>\n\n";
                }
            }
            Self::Phi => {
                for m in messages {
                    o += &format!("<|{}|>\n{}<|end|>\n", role(m.role), m.content);
                }
                if add_generation_prompt {
                    o += "<|assistant|>\n";
                }
            }
            Self::Gemma | Self::Mistral => {
                let mut system = String::new();
                let mut first_user = true;
                if self == Self::Gemma {
                    o += "<bos>";
                } else {
                    o += "<s>";
                }
                for m in messages {
                    match m.role {
                        Role::System => {
                            system.push_str(&m.content);
                            system.push_str("\n\n");
                        }
                        Role::User => {
                            let body = if first_user {
                                first_user = false;
                                format!("{system}{}", m.content)
                            } else {
                                m.content.clone()
                            };
                            if self == Self::Gemma {
                                o += &format!("<start_of_turn>user\n{body}<end_of_turn>\n");
                            } else {
                                o += &format!("[INST] {body} [/INST]");
                            }
                        }
                        Role::Assistant => {
                            if self == Self::Gemma {
                                o += &format!("<start_of_turn>model\n{}<end_of_turn>\n", m.content);
                            } else {
                                o += &format!("{}</s>", m.content);
                            }
                        }
                    }
                }
                if add_generation_prompt && self == Self::Gemma {
                    o += "<start_of_turn>model\n";
                }
            }
        }
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgufFile, GgufWriter};

    fn convo() -> Vec<Message> {
        vec![
            Message::new(Role::System, "Be brief."),
            Message::new(Role::User, "Hi"),
            Message::new(Role::Assistant, "Hello!"),
            Message::new(Role::User, "Bye"),
        ]
    }

    #[test]
    fn chatml() {
        assert_eq!(
            ChatFamily::ChatMl.render(&convo(), true),
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\nHello!<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n\
             <|im_start|>assistant\n"
        );
    }

    #[test]
    fn llama3() {
        assert_eq!(
            ChatFamily::Llama3.render(&convo()[1..2], true),
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\n"
        );
    }

    #[test]
    fn gemma_folds_system_into_first_user_turn() {
        assert_eq!(
            ChatFamily::Gemma.render(&convo(), true),
            "<bos><start_of_turn>user\nBe brief.\n\nHi<end_of_turn>\n\
             <start_of_turn>model\nHello!<end_of_turn>\n<start_of_turn>user\nBye<end_of_turn>\n\
             <start_of_turn>model\n"
        );
    }

    #[test]
    fn mistral_inst_format() {
        assert_eq!(
            ChatFamily::Mistral.render(&convo(), true),
            "<s>[INST] Be brief.\n\nHi [/INST]Hello!</s>[INST] Bye [/INST]"
        );
    }

    #[test]
    fn phi3() {
        assert_eq!(
            ChatFamily::Phi.render(&convo()[..2], false),
            "<|system|>\nBe brief.<|end|>\n<|user|>\nHi<|end|>\n"
        );
        assert!(ChatFamily::Phi
            .render(&convo()[..2], true)
            .ends_with("<|assistant|>\n"));
    }

    #[test]
    fn empty_conversation_and_stops() {
        assert_eq!(ChatFamily::ChatMl.render(&[], false), "");
        assert_eq!(
            ChatFamily::ChatMl.render(&[], true),
            "<|im_start|>assistant\n"
        );
        for f in [
            ChatFamily::ChatMl,
            ChatFamily::Llama3,
            ChatFamily::Gemma,
            ChatFamily::Mistral,
            ChatFamily::Phi,
        ] {
            assert_eq!(f.stop_strings().len(), 1);
        }
    }

    #[test]
    fn detects_family_from_metadata() {
        let build = |k: &str, v: &str| {
            let mut w = GgufWriter::new();
            w.meta(k, MetaValue::Str(v.into()));
            GgufFile::parse(w.to_bytes().unwrap()).unwrap()
        };
        let d = |k, v| ChatFamily::detect(&build(k, v));
        assert_eq!(
            d("tokenizer.chat_template", "{{'<|im_start|>'}}"),
            Some(ChatFamily::ChatMl)
        );
        assert_eq!(
            d("tokenizer.chat_template", "<|start_header_id|>"),
            Some(ChatFamily::Llama3)
        );
        assert_eq!(
            d("tokenizer.chat_template", "<start_of_turn>"),
            Some(ChatFamily::Gemma)
        );
        assert_eq!(
            d("tokenizer.chat_template", "[INST] x"),
            Some(ChatFamily::Mistral)
        );
        assert_eq!(
            d("tokenizer.chat_template", "<|assistant|>"),
            Some(ChatFamily::Phi)
        );
        assert_eq!(d("general.architecture", "qwen2"), Some(ChatFamily::ChatMl));
        assert_eq!(d("general.architecture", "gemma3"), Some(ChatFamily::Gemma));
        assert_eq!(d("general.architecture", "llama"), None);
    }
}

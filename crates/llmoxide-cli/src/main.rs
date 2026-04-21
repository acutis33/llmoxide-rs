use clap::{Parser, Subcommand, ValueEnum};
use indicatif::{ProgressBar, ProgressStyle};
use llmoxide::{Chat, Client, ClientConfig, Event, Message, ModelInfo, ResponseRequest, Role};
use rustyline::DefaultEditor;
use rustyline::error::ReadlineError;
use std::path::{Path, PathBuf};
use uuid::Uuid;

type AnyError = Box<dyn std::error::Error>;

const ANSI_GRAY: &str = "\x1b[38;5;245m";
const ANSI_RESET: &str = "\x1b[0m";
const ANSI_RED: &str = "\x1b[31m";

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
enum ProviderArg {
    Openai,
    Anthropic,
    Gemini,
    Ollama,
}

impl ProviderArg {
    fn api_key_env(self) -> &'static str {
        match self {
            ProviderArg::Openai => "OPENAI_API_KEY",
            ProviderArg::Anthropic => "ANTHROPIC_API_KEY",
            ProviderArg::Gemini => "GEMINI_API_KEY",
            ProviderArg::Ollama => "OLLAMA_API_KEY",
        }
    }

    fn model_env(self) -> &'static str {
        match self {
            ProviderArg::Openai => "OPENAI_MODEL",
            ProviderArg::Anthropic => "ANTHROPIC_MODEL",
            ProviderArg::Gemini => "GEMINI_MODEL",
            ProviderArg::Ollama => "OLLAMA_MODEL",
        }
    }
}

#[derive(Debug, Parser)]
#[command(name = "llmoxide")]
#[command(about = "Minimal CLI for llmoxide")]
struct Cli {
    #[arg(short = 'p', long, value_enum)]
    provider: Option<ProviderArg>,

    #[arg(
        short = 'o',
        long,
        default_value_t = false,
        conflicts_with = "anthropic",
        conflicts_with = "gemini",
        conflicts_with = "ollama"
    )]
    openai: bool,

    #[arg(
        short = 'a',
        long,
        default_value_t = false,
        conflicts_with = "openai",
        conflicts_with = "gemini",
        conflicts_with = "ollama"
    )]
    anthropic: bool,

    #[arg(
        short = 'g',
        long,
        default_value_t = false,
        conflicts_with = "openai",
        conflicts_with = "anthropic",
        conflicts_with = "ollama"
    )]
    gemini: bool,

    #[arg(
        short = 'l',
        long,
        default_value_t = false,
        conflicts_with = "openai",
        conflicts_with = "anthropic",
        conflicts_with = "gemini"
    )]
    ollama: bool,

    #[arg(long)]
    ollama_host: Option<String>,

    #[arg(long, global = true)]
    model: Option<String>,

    #[arg(long, global = true)]
    max_output_tokens: Option<u32>,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    Send {
        prompt: String,
    },
    Stream {
        prompt: String,
    },
    Chat {
        #[arg(long)]
        session: Option<String>,

        #[arg(long, default_value_t = false)]
        fresh: bool,

        #[arg(long)]
        model: Option<String>,

        #[arg(long)]
        max_output_tokens: Option<u32>,
    },
    Models {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

fn env(name: &str) -> String {
    std::env::var(name).unwrap_or_default()
}

fn state_dir() -> Option<PathBuf> {
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return Some(PathBuf::from(home).join(".llmoxide"));
    }
    std::env::current_dir().ok()
}

fn session_path(provider: ProviderArg, session: &str) -> Option<PathBuf> {
    let base = state_dir()?;
    let provider = match provider {
        ProviderArg::Openai => "openai",
        ProviderArg::Anthropic => "anthropic",
        ProviderArg::Gemini => "gemini",
        ProviderArg::Ollama => "ollama",
    };
    Some(
        base.join("sessions")
            .join(format!("{provider}-{session}.json")),
    )
}

fn load_chat(path: &Path) -> Option<Chat> {
    let bytes = std::fs::read(path).ok()?;
    serde_json::from_slice::<Chat>(&bytes).ok()
}

fn save_chat(path: &Path, chat: &Chat) -> Result<(), AnyError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let bytes = serde_json::to_vec_pretty(chat)?;
    std::fs::write(path, bytes)?;
    Ok(())
}

fn print_models(models: &[ModelInfo], json: bool) -> Result<(), serde_json::Error> {
    if json {
        for m in models {
            println!("{}", serde_json::to_string(m)?);
        }
        return Ok(());
    }

    if models.is_empty() {
        println!("(no models)");
        return Ok(());
    }

    let dash = "—";
    let mut rows: Vec<[String; 5]> = Vec::with_capacity(models.len());
    for m in models {
        let name = m.display_name.clone().unwrap_or_else(|| dash.to_string());
        let created = m.created_at.clone().unwrap_or_else(|| dash.to_string());
        let in_tok = m
            .max_input_tokens
            .map(|n| n.to_string())
            .unwrap_or_else(|| dash.to_string());
        let out_tok = m
            .max_output_tokens
            .map(|n| n.to_string())
            .unwrap_or_else(|| dash.to_string());
        rows.push([m.id.clone(), name, created, in_tok, out_tok]);
    }

    let headers = [
        "MODEL ID",
        "DISPLAY NAME",
        "CREATED (UTC)",
        "IN TOK",
        "OUT TOK",
    ];
    let mut w = [0usize; 5];
    for (i, h) in headers.iter().enumerate() {
        w[i] = w[i].max(h.len());
    }
    for row in &rows {
        for i in 0..5 {
            w[i] = w[i].max(row[i].len());
        }
    }

    let sep: String = (0..5)
        .map(|i| "-".repeat(w[i]))
        .collect::<Vec<_>>()
        .join("-+-");

    let print_row = |cells: [&str; 5], pad_right: [bool; 5]| {
        let mut out = String::new();
        for i in 0..5 {
            let cell = cells[i];
            let padded = if pad_right[i] {
                format!("{cell:>width$}", width = w[i])
            } else {
                format!("{cell:<width$}", width = w[i])
            };
            if i > 0 {
                out.push_str(" | ");
            }
            out.push_str(&padded);
        }
        println!("{out}");
    };

    print_row(
        [headers[0], headers[1], headers[2], headers[3], headers[4]],
        [false, false, false, true, true],
    );
    println!("{sep}");
    for row in &rows {
        print_row(
            [&row[0], &row[1], &row[2], &row[3], &row[4]],
            [false, false, false, true, true],
        );
    }

    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), AnyError> {
    let cli = Cli::parse();

    let provider = if cli.gemini {
        ProviderArg::Gemini
    } else if cli.openai {
        ProviderArg::Openai
    } else if cli.anthropic {
        ProviderArg::Anthropic
    } else if cli.ollama {
        ProviderArg::Ollama
    } else if let Some(p) = cli.provider {
        p
    } else {
        eprintln!(
            "Select a provider with -o/-a/-g/-l (or --provider openai|anthropic|gemini|ollama)."
        );
        return Ok(());
    };

    let api_key = env(provider.api_key_env());
    if provider != ProviderArg::Ollama && api_key.is_empty() {
        eprintln!("Set {}", provider.api_key_env());
        return Ok(());
    }

    let model = match cli.model {
        Some(m) => Some(m),
        None => {
            let m = env(provider.model_env());
            if m.is_empty() { None } else { Some(m) }
        }
    };

    let client = match provider {
        ProviderArg::Openai => Client::new(ClientConfig::openai(api_key)),
        ProviderArg::Anthropic => Client::new(ClientConfig::anthropic(api_key)),
        ProviderArg::Gemini => Client::new(ClientConfig::gemini(api_key)),
        ProviderArg::Ollama => {
            let host = cli.ollama_host.unwrap_or_else(|| env("OLLAMA_HOST"));
            let host = if host.is_empty() {
                "http://localhost:11434".to_string()
            } else {
                host
            };
            Client::new(ClientConfig::ollama(host))
        }
    };

    match cli.cmd {
        Cmd::Send { prompt } => {
            let mut req = match model {
                Some(m) => ResponseRequest::new(m),
                None => ResponseRequest::new_auto(),
            }
            .push_message(Message::text(Role::User, prompt));
            if let Some(max) = cli.max_output_tokens {
                req = req.max_output_tokens(max);
            }
            let resp = client.send(req).await?;
            if let Some(t) = resp.text() {
                println!("{t}");
            }
        }
        Cmd::Stream { prompt } => {
            let mut req = match model {
                Some(m) => ResponseRequest::new(m),
                None => ResponseRequest::new_auto(),
            }
            .push_message(Message::text(Role::User, prompt));
            if let Some(max) = cli.max_output_tokens {
                req = req.max_output_tokens(max);
            }
            client
                .stream(req, |ev| match ev {
                    Event::TextDelta(t) => print!("{t}"),
                    Event::ToolCall(_call) => {}
                    Event::Completed(_) => println!(),
                    _ => {}
                })
                .await?;
        }
        Cmd::Chat {
            session,
            fresh,
            model: chat_model,
            max_output_tokens: chat_max,
        } => {
            let session = session.unwrap_or_else(|| Uuid::new_v4().to_string());
            let path = session_path(provider, &session);

            let loaded = if !fresh {
                path.as_deref().and_then(load_chat)
            } else {
                None
            };

            let mut chat = match loaded {
                Some(chat) => client.chat_from(chat),
                None => match chat_model.or_else(|| model.clone()) {
                    Some(m) => client.chat(m),
                    None => client.chat_auto(),
                },
            };
            if let Some(max) = chat_max.or(cli.max_output_tokens) {
                chat.chat_mut().set_max_output_tokens(max);
            }

            if let Some(p) = path.as_deref() {
                eprintln!(
                    "{ANSI_GRAY}Chat session: {session} ({}){ANSI_RESET}",
                    p.display()
                );
            } else {
                eprintln!("{ANSI_GRAY}Chat session: {session}{ANSI_RESET}");
            }
            eprintln!("{ANSI_GRAY}Enter messages. Type 'exit' or 'quit' to leave.{ANSI_RESET}");
            let mut rl = DefaultEditor::new()?;
            loop {
                let line = match rl.readline("> ") {
                    Ok(line) => {
                        if !line.trim().is_empty() {
                            let _ = rl.add_history_entry(line.as_str());
                        }
                        line
                    }
                    Err(ReadlineError::Interrupted) => break,
                    Err(ReadlineError::Eof) => break,
                    Err(e) => return Err(Box::new(e) as AnyError),
                };

                let trimmed = line.trim();
                if trimmed.eq_ignore_ascii_case("exit") || trimmed.eq_ignore_ascii_case("quit") {
                    break;
                }
                if trimmed.is_empty() {
                    continue;
                }

                chat.push_text(Role::User, trimmed);

                let spinner = ProgressBar::new_spinner();
                spinner.set_style(
                    ProgressStyle::with_template("\x1b[38;5;245m{spinner} thinking...\x1b[0m")
                        .unwrap()
                        .tick_strings(&["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]),
                );
                spinner.enable_steady_tick(std::time::Duration::from_millis(80));

                let mut started = false;
                let mut colored = false;
                let res = chat
                    .stream(|ev| match ev {
                        Event::TextDelta(t) => {
                            if !started {
                                started = true;
                                spinner.finish_and_clear();
                            }
                            if !colored {
                                colored = true;
                                print!("{ANSI_GRAY}");
                            }
                            print!("{t}")
                        }
                        Event::ToolCall(_call) => {}
                        Event::Completed(_) => {
                            if !started {
                                spinner.finish_and_clear();
                            }
                            if colored {
                                print!("{ANSI_RESET}");
                            }
                            println!();
                        }
                        _ => {}
                    })
                    .await;

                if !started {
                    spinner.finish_and_clear();
                }

                if let Err(e) = res {
                    if colored {
                        eprintln!("{ANSI_RESET}");
                    }
                    eprintln!("{ANSI_RED}error:{ANSI_RESET} {e}");
                    eprintln!();
                    continue;
                }
            }

            if let Some(p) = path.as_deref() {
                let chat_state = chat.into_chat();
                save_chat(p, &chat_state)?;
            }

            eprintln!();
            eprintln!(
                "To resume this session later:\n  llmoxide --{} chat --session {}",
                match provider {
                    ProviderArg::Openai => "openai",
                    ProviderArg::Anthropic => "anthropic",
                    ProviderArg::Gemini => "gemini",
                    ProviderArg::Ollama => "ollama",
                },
                session
            );
        }
        Cmd::Models { json } => {
            let models = client.list_models().await?;
            print_models(&models, json)?;
        }
    }

    Ok(())
}

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use clap::{Parser, Subcommand};

use sequelrec::{load_events_csv, serve, BuildConfig, Index};

#[derive(Parser)]
#[command(
    name = "sequelrec",
    about = "Next-item recommendations from ordered sessions",
    version
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Learn forward transitions from a session,item CSV.
    Build {
        /// CSV with `session,item` rows in session order.
        #[arg(long)]
        input: PathBuf,
        /// Where to write the SEQ1 model.
        #[arg(long)]
        output: PathBuf,
        /// Fade of earlier items. 1 keeps the whole prefix at full strength.
        #[arg(long, default_value_t = 0.6)]
        decay: f64,
        /// Outgoing transitions stored for each item.
        #[arg(long, default_value_t = 50)]
        transitions: usize,
        /// Popularity blend for a non-empty query.
        #[arg(long, default_value_t = 0.05)]
        popularity_mix: f64,
        /// Keep only the last this-many events of each session.
        #[arg(long, default_value_t = 100)]
        max_session_len: usize,
    },
    /// Print the next items for a stored session or an explicit prefix.
    Recommend {
        /// Model written by `build`.
        #[arg(long)]
        index: PathBuf,
        /// Session id stored in the model.
        #[arg(long)]
        session: Option<String>,
        /// Comma-separated item ids, in order.
        #[arg(long)]
        items: Option<String>,
        /// Number of items to print.
        #[arg(long, default_value_t = 10)]
        n: usize,
        /// Keep items that already appear in the query.
        #[arg(long)]
        keep_seen: bool,
    },
    /// Serve the Sequel page and JSON API.
    Serve {
        /// Model written by `build`.
        #[arg(long)]
        index: PathBuf,
        /// Local address to bind.
        #[arg(long, default_value = "127.0.0.1:8787")]
        bind: String,
    },
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), sequelrec::Error> {
    match Cli::parse().command {
        Command::Build {
            input,
            output,
            decay,
            transitions,
            popularity_mix,
            max_session_len,
        } => {
            let started = Instant::now();
            let events = load_events_csv(&input)?;
            let index = Index::build_events(
                events,
                &BuildConfig {
                    decay,
                    transitions,
                    popularity_mix,
                    max_session_len,
                    parallel: true,
                },
            )?;
            index.save(&output)?;
            let stats = index.stats();
            println!("wrote {}", output.display());
            eprintln!(
                "sessions={} items={} events={} transitions={} build_ms={}",
                stats.sessions,
                stats.items,
                stats.events,
                stats.transitions,
                started.elapsed().as_millis()
            );
            Ok(())
        }
        Command::Recommend {
            index,
            session,
            items,
            n,
            keep_seen,
        } => {
            let index = Index::load(&index)?;
            let exclude_seen = !keep_seen;
            let recs = match (session, items) {
                (Some(session), None) => index.recommend_session(&session, n, exclude_seen)?,
                (None, Some(items)) => {
                    let history: Vec<&str> = items
                        .split(',')
                        .map(str::trim)
                        .filter(|item| !item.is_empty())
                        .collect();
                    index.recommend(history, n, exclude_seen)
                }
                (None, None) => index.recommend(Vec::<String>::new(), n, exclude_seen),
                (Some(_), Some(_)) => {
                    return Err(sequelrec::Error::InvalidConfig(
                        "pass only one of --session or --items".to_owned(),
                    ));
                }
            };
            if recs.is_empty() {
                eprintln!("no next item");
            }
            for rec in recs {
                println!("{}\t{:.6}", rec.item_id, rec.score);
            }
            Ok(())
        }
        Command::Serve { index, bind } => {
            let index = Arc::new(Index::load(&index)?);
            serve(index, &bind)
        }
    }
}

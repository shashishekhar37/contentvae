use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand};

use neighborrec::{load_interactions_csv, BuildConfig, Index};

#[derive(Parser)]
#[command(
    name = "neighborrec",
    about = "Sparse item-item kNN recommendations for large catalogs",
    version
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Build a neighbor index from a user,item CSV.
    Build {
        /// CSV with `user,item` rows. `#` comments and a header row are allowed.
        #[arg(long)]
        input: PathBuf,
        /// Where to write the NKN1 index.
        #[arg(long)]
        output: PathBuf,
        /// Neighbors stored for each item.
        #[arg(long, default_value_t = 50)]
        neighbors: usize,
        /// Minimum users who must have interacted with both items.
        #[arg(long, default_value_t = 1)]
        min_cooc: u32,
        /// Overlap penalty. 0 keeps pure cosine.
        #[arg(long, default_value_t = 0.0)]
        shrink: f64,
        /// Drop each user's earliest items beyond this distinct-item cap.
        #[arg(long, default_value_t = 500)]
        max_items_per_user: usize,
    },
    /// Print top-N items for a stored user or an explicit item history.
    Recommend {
        /// Index written by `build`.
        #[arg(long)]
        index: PathBuf,
        /// User id stored in the index.
        #[arg(long)]
        user: Option<String>,
        /// Comma-separated item ids, in history order.
        #[arg(long)]
        items: Option<String>,
        /// Number of items to print.
        #[arg(long, default_value_t = 10)]
        n: usize,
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

fn run() -> Result<(), neighborrec::Error> {
    match Cli::parse().command {
        Command::Build {
            input,
            output,
            neighbors,
            min_cooc,
            shrink,
            max_items_per_user,
        } => {
            let started = Instant::now();
            let pairs = load_interactions_csv(&input)?;
            let index = Index::build(
                pairs,
                &BuildConfig {
                    neighbors,
                    min_cooc,
                    shrink,
                    max_items_per_user,
                    parallel: true,
                },
            )?;
            index.save(&output)?;
            let stats = index.stats();
            println!("wrote {}", output.display());
            eprintln!(
                "users={} items={} interactions={} neighbor_links={} build_ms={}",
                stats.users,
                stats.items,
                stats.interactions,
                stats.neighbor_links,
                started.elapsed().as_millis()
            );
            Ok(())
        }
        Command::Recommend {
            index,
            user,
            items,
            n,
        } => {
            let index = Index::load(&index)?;
            let recs = match (user, items) {
                (Some(user), None) => index.recommend_user(&user, n)?,
                (None, Some(items)) => {
                    let history: Vec<&str> = items
                        .split(',')
                        .map(str::trim)
                        .filter(|item| !item.is_empty())
                        .collect();
                    if history.is_empty() {
                        return Err(neighborrec::Error::InvalidInteraction(
                            "pass at least one item id to --items".to_owned(),
                        ));
                    }
                    index.recommend(history, n)
                }
                (Some(_), Some(_)) => {
                    return Err(neighborrec::Error::InvalidConfig(
                        "pass only one of --user or --items".to_owned(),
                    ));
                }
                (None, None) => {
                    return Err(neighborrec::Error::InvalidConfig(
                        "pass --user or --items".to_owned(),
                    ));
                }
            };
            if recs.is_empty() {
                eprintln!("no candidates");
            }
            for rec in recs {
                println!("{}\t{:.6}", rec.item_id, rec.score);
            }
            Ok(())
        }
    }
}

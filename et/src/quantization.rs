mod centers;
mod cluster;
mod distance_loss;
mod loss;
mod recall;
mod rotate;

use std::{io, path::PathBuf};

use clap::{Args, Subcommand};

use easy_tiger::input::{DerefVectorStore, SubsetViewVectorStore, VectorStore};
use memmap2::Mmap;
use vectors::{f16, rotate::Rotator};

use cluster::{ClusterArgs, cluster};
use distance_loss::{DistanceLossArgs, distance_loss};
use loss::{LossArgs, loss};
use recall::{QuantizationRecallArgs, recall};
use rotate::{RotateArgs, rotate};

#[derive(Args)]
pub struct QuantizationArgs {
    #[command(subcommand)]
    command: Command,

    /// Input doc vector file: f16 vectors in BigANN format (an 8 byte `<len,dim>` header
    /// followed by little-endian f16 vector data).
    #[arg(short = 'v', long)]
    doc_vectors: PathBuf,

    /// Maximum number of vectors to process.
    #[arg(long)]
    doc_limit: Option<usize>,
}

#[derive(Subcommand)]
pub enum Command {
    /// Compute cluster centers and write them to an output file.
    Cluster(ClusterArgs),
    /// Compute loss resulting from quantization.
    Loss(LossArgs),
    /// Compute loss in distance computation resulting from quantization.
    DistanceLoss(DistanceLossArgs),
    /// Compute recall difference with quantization using exhaustive search.
    Recall(QuantizationRecallArgs),
    /// Apply an orthogonal rotation to each vector and write to an output file.
    Rotate(RotateArgs),
}

pub fn quantization(args: QuantizationArgs) -> io::Result<()> {
    let vectors: DerefVectorStore<f16, Mmap> = DerefVectorStore::from_file(args.doc_vectors)?;

    if let Some(limit) = args.doc_limit
        && limit < vectors.len()
    {
        let vectors = SubsetViewVectorStore::new(&vectors, (0..limit).collect());
        cmd(args.command, &vectors)
    } else {
        cmd(args.command, &vectors)
    }
}

fn cmd(cmd: Command, vectors: &(impl VectorStore<Elem = f16> + Send + Sync)) -> io::Result<()> {
    match cmd {
        Command::Cluster(args) => cluster(args, vectors),
        Command::Loss(args) => loss(args, vectors),
        Command::DistanceLoss(args) => distance_loss(args, vectors),
        Command::Recall(args) => recall(args, vectors),
        Command::Rotate(args) => rotate(args, vectors),
    }
}

/// Default seed for [`RotationArgs::rotation_seed`].
const DEFAULT_ROTATION_SEED: u64 = 11500348935374314158;

/// Arguments controlling the orthogonal rotation applied to vectors before quantization.
#[derive(Args)]
pub struct RotationArgs {
    /// Seed for an orthogonal rotation applied to all vectors before quantizing and/or comparing
    /// distances. Set to 0 to disable rotation.
    #[arg(long, default_value_t = DEFAULT_ROTATION_SEED)]
    rotation_seed: u64,
}

impl RotationArgs {
    /// Returns a rotator for vectors of `dims` dimensions, or `None` if rotation is disabled.
    fn rotator(&self, dims: usize) -> Option<Rotator> {
        (self.rotation_seed != 0).then(|| Rotator::new(dims, self.rotation_seed))
    }
}

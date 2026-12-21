//! Implement SPANN-like vector indexing on top of WiredTiger.
//!
//! This implemented by clustering the input dataset and building a graph-based index over the
//! select centroids. This index is used to build and navigate a posting index.

pub mod centroid_stats;
pub mod centroids;
pub mod postings;
pub mod rebalance;
pub mod search;

use std::{ops::RangeInclusive, sync::Arc};

use rustix::io::Errno;
use serde::{Deserialize, Serialize};
use vectors::{F32VectorCoder, F32VectorCoding, rotate::Rotator};
use wt_mdb::{
    Connection, Error, Result, Transaction,
    connection::{CreateOptionsBuilder, DropOptions},
    session::{CommitTransactionOptions, FormatString, Formatted, RollbackTransactionOptions},
};

use crate::{
    spann::centroid_stats::CentroidCounts,
    vamana::{
        GraphConfig, GraphSearchParams,
        wt::{TableGraphVectorIndex, TransactionGraphVectorIndex, read_app_metadata},
    },
};

/// Configuration for the SPANN index.
#[derive(Serialize, Deserialize, Clone, Copy)]
pub struct IndexConfig {
    /// Parameters used to search the head index when selecting centroids.
    pub head_search_params: GraphSearchParams,
    /// Vector coding used for each posting vector.
    pub posting_coder: F32VectorCoding,
    /// Minimum centroid length in vectors.
    ///
    /// Centroids with fewer vectors will be removed from the index and their vectors will be
    /// reassigned to other centroids.
    pub min_centroid_len: usize,
    /// Maximum centroid length in vectors.
    ///
    /// Centroids with more vectors than this will be split into 2 centroids and their vectors will
    /// be reassigned to other centroids. Vectors in nearby centroids may also be reassigned.
    pub max_centroid_len: usize,
    /// Vector coding used to build a vector id keyed vector table for re-ranking results.
    pub rerank_format: F32VectorCoding,
    /// If true, posting vectors are stored as residuals `v - c` against their assigned centroid
    /// instead of absolute vectors. Queries are adjusted per centroid (`q - c`). The
    /// raw_vectors rerank table always stores uncentered vectors.
    #[serde(default)]
    pub center_postings: bool,
    /// If true, read rerank vectors during centroid splits to generate new centroids.
    ///
    /// Using higher fidelity vectors can result in much more accurate centroid generation that is
    /// does a better job partitioning vectors and is less prone to split/merge repetition cycles.
    /// It also costs more since we need perform a random read for each vector.
    #[serde(default)]
    pub split_rerank_vectors: bool,
    /// Seed for an orthogonal rotation applied to all vectors on ingress (both ingestion and
    /// search).
    ///
    /// When set the index builds a [`Rotator`] sized to the head dimensions and applies it to
    /// every f32 vector as it enters the index. The rotation preserves distances and inner
    /// products but reshapes the component distribution to reduce quantization error. The seed
    /// must remain fixed for the life of the index. `None` disables rotation.
    #[serde(default)]
    pub rotation_seed: Option<u64>,
}

impl IndexConfig {
    /// Range of minimum and maximum centroid lengths.
    pub fn centroid_len_range(&self) -> RangeInclusive<usize> {
        self.min_centroid_len..=self.max_centroid_len
    }
}

#[derive(Clone)]
struct TableNames {
    // Table that maps (centroid_id,record_id) -> quantized vector.
    // Ranges of this table are searched based on the outcome of searching the head.
    postings: String,
    // Table that maps record_id -> centroid_id.
    // This table is necessary when deleting a vector to locate rows posting rows to delete.
    // It may also be useful for determining matching centroids in a filtered search.
    centroids: String,
    // Table that maps centroid_id -> primary_count.
    // These pre-aggregated statistics are used to balance the index and influence search.
    centroid_stats: String,
    // Table that maps record_id -> raw vector.
    // This is used for re-scoring after a SPANN search.
    raw_vectors: String,
}

impl TableNames {
    fn from_index_name(index_name: &str) -> Self {
        Self {
            postings: format!("{index_name}.postings"),
            centroids: format!("{index_name}.centroids"),
            centroid_stats: format!("{index_name}.centroid_stats"),
            raw_vectors: format!("{index_name}.raw_vectors"),
        }
    }

    fn record_table_names(&self) -> impl Iterator<Item = &str> {
        [self.centroids.as_str(), self.raw_vectors.as_str()].into_iter()
    }

    fn all_names(&self) -> impl Iterator<Item = &str> {
        [
            self.postings.as_str(),
            self.centroids.as_str(),
            self.centroid_stats.as_str(),
            self.raw_vectors.as_str(),
        ]
        .into_iter()
    }
}

pub struct TableIndex {
    // Head vector index containing the centroids.
    head: Arc<TableGraphVectorIndex>,
    table_names: TableNames,
    config: IndexConfig,
    // Orthogonal rotation applied to vectors on ingress, present iff `config.rotation_seed` is set.
    rotator: Option<Rotator>,
}

impl TableIndex {
    /// Build the ingress rotator described by `config`, sized to `dimensions`.
    fn build_rotator(config: &IndexConfig, dimensions: usize) -> Option<Rotator> {
        config
            .rotation_seed
            .map(|seed| Rotator::new(dimensions, seed))
    }

    pub fn head_config(&self) -> &Arc<TableGraphVectorIndex> {
        &self.head
    }

    pub fn config(&self) -> &IndexConfig {
        &self.config
    }

    /// Orthogonal rotation applied to every f32 vector entering the index (ingestion and search),
    /// or `None` when [`IndexConfig::rotation_seed`] is unset.
    pub fn rotator(&self) -> Option<&Rotator> {
        self.rotator.as_ref()
    }

    pub fn new_posting_coder(&self) -> Box<dyn F32VectorCoder> {
        self.config
            .posting_coder
            .coder(self.head_config().config().dimensions.get())
    }

    pub fn new_rerank_coder(&self) -> Box<dyn F32VectorCoder> {
        self.config
            .rerank_format
            .coder(self.head_config().config().dimensions.get())
    }

    pub fn posting_vector_len(&self) -> usize {
        self.new_posting_coder().byte_len()
    }

    pub fn from_db(connection: &Arc<Connection>, index_name: &str) -> std::io::Result<Self> {
        let head = Arc::new(TableGraphVectorIndex::from_db(
            connection,
            &Self::head_name(index_name),
        )?);

        let table_names = TableNames::from_index_name(index_name);
        let txn = connection.begin_transaction(None)?;
        let config: IndexConfig = serde_json::from_str(
            &read_app_metadata(&txn, &table_names.postings).ok_or(Error::not_found_error())??,
        )?;
        let rotator = Self::build_rotator(&config, head.config().dimensions.get());
        Ok(Self {
            head,
            table_names,
            config,
            rotator,
        })
    }

    pub fn from_init(
        index_name: &str,
        head_config: GraphConfig,
        spann_config: IndexConfig,
    ) -> Self {
        let head = Arc::new(
            TableGraphVectorIndex::from_init(head_config, &Self::head_name(index_name)).unwrap(),
        );
        let rotator = Self::build_rotator(&spann_config, head.config().dimensions.get());
        Self {
            head,
            table_names: TableNames::from_index_name(index_name),
            config: spann_config,
            rotator,
        }
    }

    pub fn init_index(
        connection: &Arc<Connection>,
        index_name: &str,
        head_config: GraphConfig,
        spann_config: IndexConfig,
    ) -> std::io::Result<Self> {
        let head_dimensions = head_config.dimensions;
        let head = Arc::new(TableGraphVectorIndex::init_index(
            connection,
            head_config,
            &Self::head_name(index_name),
        )?);
        let table_names = TableNames::from_index_name(index_name);
        for table_name in table_names.record_table_names() {
            connection.create_table(
                table_name,
                Some(
                    CreateOptionsBuilder::default()
                        .key_format::<i64>()
                        .value_format::<Vec<u8>>()
                        .into(),
                ),
            )?;
        }
        connection.create_table(
            &table_names.centroid_stats,
            Some(
                CreateOptionsBuilder::default()
                    .key_format::<u32>()
                    .value_format::<CentroidCounts>()
                    .into(),
            ),
        )?;
        let posting_vector_len = spann_config
            .posting_coder
            .coder(head_dimensions.get())
            .byte_len();
        let leaf_page_size = crate::posting_block::leaf_page_max(
            spann_config.max_centroid_len,
            posting_vector_len,
            4096,
        ) as u32;
        connection.create_table(
            &table_names.postings,
            Some(
                CreateOptionsBuilder::default()
                    .key_format::<u32>()
                    .value_format::<Vec<u8>>()
                    .app_metadata(&serde_json::to_string(&spann_config)?)
                    .leaf_page_max(leaf_page_size)
                    .leaf_value_max(leaf_page_size)
                    .into(),
            ),
        )?;
        let rotator = Self::build_rotator(&spann_config, head_dimensions.get());
        Ok(Self {
            head,
            table_names,
            config: spann_config,
            rotator,
        })
    }

    pub fn drop_tables(
        connection: &Arc<Connection>,
        index_name: &str,
        options: &Option<DropOptions>,
    ) -> Result<()> {
        TableGraphVectorIndex::drop_tables(connection, &Self::head_name(index_name), options)?;
        for table_name in TableNames::from_index_name(index_name).all_names() {
            connection.drop_table(table_name, options.clone())?;
        }
        Ok(())
    }

    pub fn centroid_assignments_table_name(&self) -> &str {
        &self.table_names.centroids
    }

    pub fn postings_table_name(&self) -> &str {
        &self.table_names.postings
    }

    pub fn centroid_stats_table_name(&self) -> &str {
        &self.table_names.centroid_stats
    }

    pub fn raw_vectors_table_name(&self) -> &str {
        &self.table_names.raw_vectors
    }

    fn head_name(index_name: &str) -> String {
        format!("{index_name}.head")
    }
}

/// A value in the centroid assignment table.
///
/// This maps a record to its assigned centroid.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct CentroidAssignment {
    pub primary_id: u32,
}

impl CentroidAssignment {
    pub fn new(primary_id: u32) -> Self {
        Self { primary_id }
    }

    pub fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        std::iter::once(self.primary_id)
    }
}

impl Formatted for CentroidAssignment {
    const FORMAT: FormatString = FormatString::new(c"u");

    type Ref<'a> = Self;

    #[inline(always)]
    fn to_formatted_ref(&self) -> Self::Ref<'_> {
        *self
    }

    #[inline(always)]
    fn pack(value: Self::Ref<'_>, packed: &mut Vec<u8>) -> Result<()> {
        packed.resize(4, 0);
        packed.copy_from_slice(&value.primary_id.to_le_bytes());
        Ok(())
    }

    #[inline(always)]
    fn unpack<'b>(packed: &'b [u8]) -> Result<Self::Ref<'b>> {
        if packed.len() != 4 {
            return Err(Error::errno(Errno::INVAL));
        }
        Ok(Self {
            primary_id: u32::from_le_bytes(packed.try_into().unwrap()),
        })
    }
}

pub struct TransactionIndex {
    index: Arc<TableIndex>,
    head: TransactionGraphVectorIndex,
}

impl TransactionIndex {
    pub fn new(index: &Arc<TableIndex>, transaction: Transaction) -> Self {
        let head = TransactionGraphVectorIndex::new(Arc::clone(index.head_config()), transaction);
        Self {
            index: index.clone(),
            head,
        }
    }

    pub fn transaction(&self) -> &Transaction {
        self.head.transaction()
    }

    pub fn head(&self) -> &TransactionGraphVectorIndex {
        &self.head
    }

    pub fn index(&self) -> &Arc<TableIndex> {
        &self.index
    }

    /// Commit the underlying [`Transaction`] with the provided options.
    pub fn commit(self, options: Option<CommitTransactionOptions>) -> Result<()> {
        self.head.commit(options)
    }

    /// Rollback the underlying [`Transaction`] with the provided options.
    pub fn rollback(self, options: Option<RollbackTransactionOptions>) -> Result<()> {
        self.head.rollback(options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_config_deserializes_without_center_postings() {
        // Indexes created before `center_postings` existed lack the key entirely; the
        // serde default must keep them loadable.
        let json = r#"{"head_search_params":{"beam_width":16,"num_rerank":0},"posting_coder":"F32","min_centroid_len":4,"max_centroid_len":8,"rerank_format":"F32"}"#;
        let config: IndexConfig = serde_json::from_str(json).unwrap();
        assert!(!config.center_postings);
    }

    #[test]
    fn index_config_roundtrips_center_postings() {
        let config = IndexConfig {
            head_search_params: GraphSearchParams {
                beam_width: std::num::NonZero::new(16).unwrap(),
                num_rerank: 0,
                patience: None,
            },
            posting_coder: F32VectorCoding::F32,
            min_centroid_len: 4,
            max_centroid_len: 8,
            rerank_format: F32VectorCoding::F32,
            center_postings: true,
            split_rerank_vectors: false,
            rotation_seed: None,
        };
        let json = serde_json::to_string(&config).unwrap();
        let roundtripped: IndexConfig = serde_json::from_str(&json).unwrap();
        assert!(roundtripped.center_postings);
    }
}

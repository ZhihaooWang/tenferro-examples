use std::collections::BTreeMap;

#[cfg(test)]
#[path = "schedule/tests.rs"]
mod tests;

pub(super) struct Bucket {
    pub matrices: Vec<usize>,
    pub vectors: Vec<usize>,
    pub width: usize,
}

pub(super) struct Schedule {
    pub buckets: Vec<Bucket>,
    pub restore: Vec<usize>,
}

pub(super) fn build(indices: &[i64], groups: usize) -> Schedule {
    let mut rows_by_matrix = vec![Vec::new(); groups];
    for (sample, &matrix) in indices.iter().enumerate() {
        rows_by_matrix[matrix as usize].push(sample);
    }

    let mut classes: BTreeMap<u32, Vec<(usize, Vec<usize>)>> = BTreeMap::new();
    for (matrix, rows) in rows_by_matrix.into_iter().enumerate() {
        if !rows.is_empty() {
            let exponent = usize::BITS - (rows.len() - 1).leading_zeros();
            classes.entry(exponent).or_default().push((matrix, rows));
        }
    }

    let mut buckets = Vec::with_capacity(classes.len());
    let mut restore = vec![0; indices.len()];
    let mut offset = 0;
    for class in classes.into_values() {
        let width = class.iter().map(|(_, rows)| rows.len()).max().unwrap();
        let mut matrices = Vec::with_capacity(class.len());
        let mut vectors = Vec::with_capacity(width * class.len());
        for (matrix, rows) in class {
            matrices.push(matrix);
            for &sample in &rows {
                restore[sample] = offset + vectors.len();
                vectors.push(sample);
            }
            vectors.resize(matrices.len() * width, rows[0]);
        }
        offset += vectors.len();
        buckets.push(Bucket {
            matrices,
            vectors,
            width,
        });
    }
    Schedule { buckets, restore }
}

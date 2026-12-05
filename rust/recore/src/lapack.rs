//! Dense symmetric positive-definite inverse through reference LAPACK.
//!
//! `dpotrf` + `dpotri` is the same Cholesky inverse a BLAS-backed NumPy uses
//! for this Gram matrix. The system packages are `liblapack.so.3` and
//! `libblas.so.3`; `build.rs` links those sonames.

use crate::Error;

extern "C" {
    fn dpotrf_(uplo: *const i8, n: *const i32, a: *mut f64, lda: *const i32, info: *mut i32);
    fn dpotri_(uplo: *const i8, n: *const i32, a: *mut f64, lda: *const i32, info: *mut i32);
}

/// Invert `a` in place. `a` is column-major and symmetric. On success the
/// full inverse occupies `a`.
pub fn invert_spd(a: &mut [f64], n: usize) -> Result<(), Error> {
    if n == 0 || a.len() != n * n {
        return Err(Error::Model(format!(
            "expected a {n} by {n} matrix, found {} entries",
            a.len()
        )));
    }
    let n_i =
        i32::try_from(n).map_err(|_| Error::Model(format!("matrix order {n} exceeds i32")))?;
    let uplo = b'L' as i8;
    let mut info = 0i32;
    unsafe {
        dpotrf_(&uplo, &n_i, a.as_mut_ptr(), &n_i, &mut info);
    }
    if info != 0 {
        return Err(Error::Model(format!(
            "LAPACK dpotrf failed with info={info} for a {n} by {n} Gram matrix"
        )));
    }
    unsafe {
        dpotri_(&uplo, &n_i, a.as_mut_ptr(), &n_i, &mut info);
    }
    if info != 0 {
        return Err(Error::Model(format!(
            "LAPACK dpotri failed with info={info} for a {n} by {n} Gram matrix"
        )));
    }
    // dpotri writes the lower triangle. Mirror it into the upper triangle.
    for col in 0..n {
        for row in 0..col {
            a[row + col * n] = a[col + row * n];
        }
    }
    Ok(())
}

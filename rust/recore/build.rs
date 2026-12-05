fn main() {
    // Debian/Ubuntu ship the versioned sonames without a liblapack.so symlink
    // unless the -dev package is installed.
    println!("cargo:rustc-link-arg=-l:liblapack.so.3");
    println!("cargo:rustc-link-arg=-l:libblas.so.3");
    println!("cargo:rerun-if-changed=build.rs");
}

//! Golden values from the published listings.
//!
//! `pcg3d` values match shader-lab#42's NumPy prototype (`pcg_lab.pcg3d`),
//! which was measured bit-identical on NVIDIA/Vulkan and lavapipe; the
//! SplitMix64 sequence is Vigna's reference output for seed 1234567. The
//! remaining values come from an independent Python transcription of the
//! same listings.

use hash_kernels::{
    GOLDEN_GAMMA, KEY_DERIVATION_TAG, cell_hash2, cell_hash3, cell_key2, cell_key3, derive_key,
    fmix64, lowbias32, pcg3d, pcg4d, splitmix64, stream_key, unit_f32, unit_f64,
};

#[test]
fn pcg3d_matches_the_published_listing() {
    assert_eq!(pcg3d([0, 0, 0]), [0x9baf_d7c6, 0xa8e8_8a6b, 0x3f15_482c]);
    assert_eq!(pcg3d([1, 2, 3]), [0xfa9f_79a6, 0x48f2_f44c, 0x596f_5ab1]);
    assert_eq!(
        pcg3d([u32::MAX, 0, 12345]),
        [0x6807_5acb, 0xb038_3bd5, 0xfa27_e099]
    );
    assert_eq!(
        pcg3d([123_456_789, 987_654_321, 0xdead_beef]),
        [0x449e_3bb2, 0x518d_93ee, 0xfec8_7bb5]
    );
    assert_eq!(
        pcg3d([u32::MAX, u32::MAX - 1, 7]),
        [0xf965_c5e4, 0x8f1a_a239, 0xe1e1_d20c]
    );
}

#[test]
fn pcg4d_matches_the_published_listing() {
    assert_eq!(
        pcg4d([0, 0, 0, 0]),
        [0x0f02_f829, 0x2d56_8769, 0x32b0_c43b, 0xd325_48ea]
    );
    assert_eq!(
        pcg4d([1, 2, 3, 4]),
        [0x3622_cd16, 0xf114_71d8, 0xe110_9b3f, 0x02b9_4c2f]
    );
    assert_eq!(
        pcg4d([u32::MAX, 0, 12345, 0xdead_beef]),
        [0xc98b_5531, 0x8adc_5fd1, 0x8aef_46c2, 0xeedd_b426]
    );
}

#[test]
fn lowbias32_matches_the_published_listing() {
    assert_eq!(lowbias32(0), 0);
    assert_eq!(lowbias32(1), 0x6889_90c0);
    assert_eq!(lowbias32(0xdead_beef), 0xe628_c683);
    assert_eq!(lowbias32(u32::MAX), 0x6768_824a);
}

#[test]
fn splitmix64_reproduces_the_reference_sequence() {
    // Vigna's splitmix64.c seeded with 1234567.
    let expected: [u64; 5] = [
        6_457_827_717_110_365_317,
        3_203_168_211_198_807_973,
        9_817_491_932_198_370_423,
        4_593_380_528_125_082_431,
        16_408_922_859_458_223_821,
    ];
    let mut state: u64 = 1_234_567;
    for value in expected {
        assert_eq!(splitmix64(state), value);
        state = state.wrapping_add(GOLDEN_GAMMA);
    }
    assert_eq!(splitmix64(0), 0xe220_a839_7b1d_cdaf);
}

#[test]
fn fmix64_matches_the_published_listing() {
    assert_eq!(fmix64(0), 0);
    assert_eq!(fmix64(1), 0xb456_bcfc_34c2_cb2c);
    assert_eq!(fmix64(0x0123_4567_89ab_cdef), 0x87cb_fbfe_8902_2cea);
    assert_eq!(fmix64(u64::MAX), 0x64b5_720b_4b82_5f21);
}

#[test]
fn derive_key_is_versioned_and_length_prefixed() {
    assert_eq!(KEY_DERIVATION_TAG, b"rust-kernels.derive_key.v1");
    assert_eq!(derive_key(0, b"world", b"greyhaven"), 0x703e_b7a5_6668_8389);
    assert_eq!(derive_key(42, b"terrain", b""), 0x1d1a_a750_3e92_e32c);
    // Field boundaries are part of the key.
    assert_eq!(derive_key(0, b"ab", b"c"), 0x26a4_1e57_6b18_2e2f);
    assert_eq!(derive_key(0, b"a", b"bc"), 0x0508_1cd2_689d_4cfa);
}

#[test]
fn cell_hashes_match_the_documented_composition() {
    let key = 0x0123_4567_89ab_cdef;
    assert_eq!(
        cell_hash2(key, -1, 2, 0),
        [0x11e5_d091, 0xea7a_79b5, 0x9500_5327, 0xaf6e_276c]
    );
    assert_eq!(
        cell_hash3(key, -1, 2, -3, 7),
        [0x89c7_c70e, 0xcfae_8e13, 0xe8fb_8064, 0x8dc6_1dfe]
    );

    let k = stream_key(key, 0);
    assert_eq!(
        cell_hash2(key, -1, 2, 0),
        pcg4d([u32::MAX, 2, k as u32, (k >> 32) as u32])
    );
    assert_eq!(cell_key2(key, -1, 2, 0), 0xea7a_79b5_11e5_d091);
    assert_eq!(cell_key3(key, -1, 2, -3, 7), 0xcfae_8e13_89c7_c70e);
}

#[test]
fn unit_floats_take_the_top_bits_and_never_reach_one() {
    assert_eq!(unit_f32(0), 0.0);
    assert_eq!(unit_f32(0xff), 0.0);
    assert_eq!(unit_f32(0x8000_0000), 0.5);
    assert_eq!(unit_f32(u32::MAX), 1.0 - f32::EPSILON / 2.0);
    assert!(unit_f32(u32::MAX) < 1.0);

    assert_eq!(unit_f64(0), 0.0);
    assert_eq!(unit_f64(0x7ff), 0.0);
    assert_eq!(unit_f64(1 << 63), 0.5);
    assert_eq!(unit_f64(u64::MAX), 1.0 - f64::EPSILON / 2.0);
    assert!(unit_f64(u64::MAX) < 1.0);
}

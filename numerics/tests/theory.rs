use latent_pde::checks;
macro_rules! check_test {
    ($name:ident,$check:ident) => {
        #[test]
        fn $name() {
            let result = checks::$check();
            assert!(result.is_ok(), "{}", result.unwrap_err());
        }
    };
}
check_test!(python_map_loss_and_deployment, grid_and_map);
check_test!(adjoint_autograd_and_finite_differences, gradients);
check_test!(binary_reduction_and_published_trajectory, binary_reduction);
check_test!(restricted_sign_laws, sign_laws);
check_test!(example_three_full_published_path, example_three);
check_test!(python_quantizers, quantizers);
check_test!(certificates_and_exhaustive_radius, certificates_and_radius);
check_test!(published_curvature_and_variance, curvature_and_variance);
check_test!(theorem_five_and_counterexample, latent_flip_monte_carlo);
check_test!(theorem_six_and_counterexample, first_order_monte_carlo);
check_test!(estimators_bits_csv_rng, estimators);

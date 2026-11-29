#ifndef PARAMETERS_H_
#define PARAMETERS_H_

#include <ac_fixed.h>
#include <ac_int.h>

#include "nnet_utils/nnet_code_gen.h"
#include "nnet_utils/nnet_helpers.h"
// hls-fpga-machine-learning insert includes
#include "nnet_utils/nnet_activation.h"
#include "nnet_utils/nnet_activation_stream.h"
#include "nnet_utils/nnet_gemm_ip.h"
#include "nnet_utils/nnet_gemm_stream.h"

// hls-fpga-machine-learning insert weights
#include "weights/weight10.h"
#include "weights/weight10_gemm_cols.h"
#include "weights/bias10.h"
#include "weights/weight11.h"
#include "weights/weight11_gemm_cols.h"
#include "weights/bias11.h"
#include "weights/weight12.h"
#include "weights/weight12_gemm_cols.h"
#include "weights/bias12.h"

// hls-fpga-machine-learning insert layer-config
// gemm_fc1
struct config10 : nnet::gemm_config {
    static const unsigned n_in = 96;
    static const unsigned n_out = 160;
    static const unsigned n_patches = 1;
    static const unsigned gemm_m = 1;
    static const unsigned gemm_k = 96;
    static const unsigned gemm_n = 160;
    static const unsigned gemm_ip_id = 10;
    // Microarchitecture knobs consumed by the generic (behavioral-HLS) GEMM core:
    // the reuse loop trip count and the multiplier ALLOCATION cap (same as the
    // Vivado writer's own gemm_const_weights_config_template).
    static const unsigned reuse_factor = 1;
    static const unsigned multiplier_limit = 15360;
    typedef gemm_fc1_weight_t weight_t;
    typedef gemm_fc1_bias_t bias_t;
    typedef gemm_fc1_accum_t accum_t;
    template<class x_T, class y_T>
    using product = nnet::product::mult<x_T, y_T>;
    static const bool weights_row_major = false;
    typedef nnet::array<weight_t, gemm_k> weight_beat_t;
    static weight_beat_t* gemm_weight_beats() { return weight10_gemm_cols; }
    typedef weight_beat_t weight_col_t;
    static weight_col_t* gemm_weight_cols() { return weight10_gemm_cols; }
    static bias_t* gemm_bias() { return bias10; }
};

// gemm_fc2
struct config11 : nnet::gemm_config {
    static const unsigned n_in = 160;
    static const unsigned n_out = 48;
    static const unsigned n_patches = 1;
    static const unsigned gemm_m = 1;
    static const unsigned gemm_k = 160;
    static const unsigned gemm_n = 48;
    static const unsigned gemm_ip_id = 11;
    // Microarchitecture knobs consumed by the generic (behavioral-HLS) GEMM core:
    // the reuse loop trip count and the multiplier ALLOCATION cap (same as the
    // Vivado writer's own gemm_const_weights_config_template).
    static const unsigned reuse_factor = 1;
    static const unsigned multiplier_limit = 7680;
    typedef gemm_fc2_weight_t weight_t;
    typedef gemm_fc2_bias_t bias_t;
    typedef gemm_fc2_accum_t accum_t;
    template<class x_T, class y_T>
    using product = nnet::product::mult<x_T, y_T>;
    static const bool weights_row_major = false;
    typedef nnet::array<weight_t, gemm_k> weight_beat_t;
    static weight_beat_t* gemm_weight_beats() { return weight11_gemm_cols; }
    typedef weight_beat_t weight_col_t;
    static weight_col_t* gemm_weight_cols() { return weight11_gemm_cols; }
    static bias_t* gemm_bias() { return bias11; }
};

// relu2
struct relu_config7 : nnet::activ_config {
    static const unsigned n_in = 48;
    static const unsigned table_size = 4194304;
    static const unsigned io_type = nnet::io_stream;
    static const unsigned reuse_factor = 1;
    typedef relu2_table_t table_t;
};

// gemm_fc3
struct config12 : nnet::gemm_config {
    static const unsigned n_in = 48;
    static const unsigned n_out = 10;
    static const unsigned n_patches = 1;
    static const unsigned gemm_m = 1;
    static const unsigned gemm_k = 48;
    static const unsigned gemm_n = 10;
    static const unsigned gemm_ip_id = 12;
    // Microarchitecture knobs consumed by the generic (behavioral-HLS) GEMM core:
    // the reuse loop trip count and the multiplier ALLOCATION cap (same as the
    // Vivado writer's own gemm_const_weights_config_template).
    static const unsigned reuse_factor = 1;
    static const unsigned multiplier_limit = 480;
    typedef gemm_fc3_weight_t weight_t;
    typedef gemm_fc3_bias_t bias_t;
    typedef gemm_fc3_accum_t accum_t;
    template<class x_T, class y_T>
    using product = nnet::product::mult<x_T, y_T>;
    static const bool weights_row_major = false;
    typedef nnet::array<weight_t, gemm_k> weight_beat_t;
    static weight_beat_t* gemm_weight_beats() { return weight12_gemm_cols; }
    typedef weight_beat_t weight_col_t;
    static weight_col_t* gemm_weight_cols() { return weight12_gemm_cols; }
    static bias_t* gemm_bias() { return bias12; }
};


#endif

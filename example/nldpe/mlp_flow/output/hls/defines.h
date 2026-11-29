#ifndef DEFINES_H_
#define DEFINES_H_

#include "nnet_utils/nnet_types.h"
#include <ac_channel.h>
#include <ac_fixed.h>
#include <ac_int.h>
#include <cstddef>
#include <cstdio>

// hls-fpga-machine-learning insert numbers

// hls-fpga-machine-learning insert layer-precision
typedef nnet::array<ac_fixed<8,8,true,AC_RND,AC_WRAP>, 96*1> x_t;
typedef ac_fixed<16,6,true> gemm_fc1_accum_t;
typedef nnet::array<ac_fixed<8,8,true>, 160*1> layer10_t;
typedef ac_fixed<8,8,true> gemm_fc1_weight_t;
typedef ac_fixed<2,32,false> gemm_fc1_bias_t;
typedef ac_fixed<16,6,true> gemm_fc2_accum_t;
typedef nnet::array<ac_fixed<8,8,true>, 48*1> layer11_t;
typedef ac_fixed<8,8,true> gemm_fc2_weight_t;
typedef ac_fixed<2,32,false> gemm_fc2_bias_t;
typedef nnet::array<ac_fixed<8,8,true>, 48*1> relu2_t;
typedef ac_fixed<18,8,true> relu2_table_t;
typedef ac_fixed<16,6,true> gemm_fc3_accum_t;
typedef nnet::array<ac_fixed<8,8,true>, 10*1> result_t;
typedef ac_fixed<8,8,true> gemm_fc3_weight_t;
typedef ac_fixed<2,32,false> gemm_fc3_bias_t;

#endif

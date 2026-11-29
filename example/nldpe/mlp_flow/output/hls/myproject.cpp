#include <iostream>

#include "myproject.h"
#include "parameters.h"

#include <mc_scverify.h>

// hls-fpga-machine-learning insert global-layer-declarations
// hls-fpga-machine-learning insert stage-wrapper-definitions
#pragma hls_design block
void gemm_fc1_stage(
    ac_channel<x_t> &x,
    ac_channel<layer10_t> &layer10_out
) {
    
    
    nnet::gemm_stream_const_weights<x_t, layer10_t, config10>(x, layer10_out);
}

#pragma hls_design block
void gemm_fc2_stage(
    ac_channel<layer10_t> &layer10_out,
    ac_channel<layer11_t> &layer11_out
) {
    
    
    nnet::gemm_stream_const_weights<layer10_t, layer11_t, config11>(layer10_out, layer11_out);
}

#pragma hls_design block
void relu2_stage(
    ac_channel<layer11_t> &layer11_out,
    ac_channel<relu2_t> &layer7_out
) {
    
    
    nnet::relu<layer11_t, relu2_t, relu_config7>(layer11_out, layer7_out);
}

#pragma hls_design block
void gemm_fc3_stage(
    ac_channel<relu2_t> &layer7_out,
    ac_channel<result_t> &layer12_out
) {
    
    
    nnet::gemm_stream_const_weights<relu2_t, result_t, config12>(layer7_out, layer12_out);
}


#pragma hls_design top
// hls-fpga-machine-learning insert IFSynPragmas
#pragma hls_resource x:rsc variables="x" map_to_module="ccs_ioport.ccs_in_wait"
#pragma hls_resource layer12_out:rsc variables="layer12_out" map_to_module="ccs_ioport.ccs_out_wait"
void CCS_BLOCK(myproject)(
    ac_channel<x_t> &x,
    ac_channel<result_t> &layer12_out
) {

    // hls-fpga-machine-learning insert IO
    // #pragma HLS INTERFACE axis port=x,layer12_out 
    // #pragma HLS DATAFLOW 

#ifndef __SYNTHESIS__
    static bool loaded_weights = false;
    if (!loaded_weights) {
        // hls-fpga-machine-learning insert load weights
        nnet::load_weights_from_txt<gemm_fc1_weight_t, 15360>(weight10, "weight10.txt");
        nnet::load_weights_from_txt<gemm_fc1_bias_t, 160>(bias10, "bias10.txt");
        nnet::load_weights_from_txt<gemm_fc2_weight_t, 7680>(weight11, "weight11.txt");
        nnet::load_weights_from_txt<gemm_fc2_bias_t, 48>(bias11, "bias11.txt");
        nnet::load_weights_from_txt<gemm_fc3_weight_t, 480>(weight12, "weight12.txt");
        nnet::load_weights_from_txt<gemm_fc3_bias_t, 10>(bias12, "bias12.txt");
        loaded_weights = true;
    }
#endif

    // ****************************************
    // NETWORK INSTANTIATION
    // ****************************************

    // hls-fpga-machine-learning insert layers

    #pragma hls_fifo_depth 1
    static ac_channel<layer10_t> layer10_out/*("layer10_out")*/;
    
    gemm_fc1_stage(x, layer10_out); // gemm_fc1

    #pragma hls_fifo_depth 1
    static ac_channel<layer11_t> layer11_out/*("layer11_out")*/;
    
    gemm_fc2_stage(layer10_out, layer11_out); // gemm_fc2

    #pragma hls_fifo_depth 1
    static ac_channel<relu2_t> layer7_out/*("layer7_out")*/;
    
    relu2_stage(layer11_out, layer7_out); // relu2

    gemm_fc3_stage(layer7_out, layer12_out); // gemm_fc3

}

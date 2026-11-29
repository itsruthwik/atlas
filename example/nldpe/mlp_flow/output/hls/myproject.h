#ifndef MYPROJECT_H_
#define MYPROJECT_H_

#include <ac_channel.h>
#include <ac_fixed.h>
#include <ac_int.h>

#include "defines.h"

// Prototype of top level function for C-synthesis
void myproject(
    ac_channel<x_t> &x,
    ac_channel<result_t> &layer12_out
);

#endif

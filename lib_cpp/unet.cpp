#include <iostream>
#include <pybind11/pybind11.h>

#include <torch/torch.h>
#include <torch/extension.h>

namespace py = pybind11; 

torch::Tensor some_fn(){
    return torch::randn({3,3});
}

PYBIND11_MODULE(unet_lib, handle){
    handle.doc() = "Hola";
    handle.def("Example", &some_fn);
}
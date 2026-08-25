# Copyright 2026 The OpenXLA Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

load("@xla//third_party/rules_python/python:py_test.bzl", "py_test")
load("//xla:pytype.bzl", "pytype_strict_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//tensorflow:license"],
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

pytype_strict_library(
    name = "benchmark_configs",
    testonly = True,
    srcs = ["benchmark_configs.py"],
    deps = [
        "//third_party/py/immutabledict",
        "//third_party/py/jax",
        "//third_party/py/jax/experimental:pallas_tpu",
        "//xla/benchmarks/jax_microbenchmarks:matmul_lib",
        "//xla/benchmarks/pallas_microbenchmarks:dense_matmul_lib",
        "//xla/benchmarks/pallas_microbenchmarks:subchannel_matmul_lib",
    ],
)

py_test(
    name = "benchmark_configs_test",
    srcs = ["benchmark_configs_test.py"],
    deps = [
        ":benchmark_configs",
        "//third_party/py/jax",
        "//third_party/py/jax/experimental:pallas_tpu",
        "//xla/benchmarks/jax_microbenchmarks:matmul_lib",
        "//xla/benchmarks/pallas_microbenchmarks:dense_matmul_lib",
        "//xla/benchmarks/pallas_microbenchmarks:subchannel_matmul_lib",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

pytype_strict_library(
    name = "results_utils",
    testonly = True,
    srcs = ["results_utils.py"],
    deps = [
        "//third_party/py/numpy",
        "//third_party/py/pandas",
        "//xla/benchmarks/core:benchmark",
        "//xla/benchmarks/jax_microbenchmarks:jax_profiler_utils",
        "@absl_py//absl/logging",
    ],
)

py_test(
    name = "results_utils_test",
    srcs = ["results_utils_test.py"],
    deps = [
        ":results_utils",
        "//third_party/py/jax",
        "//third_party/py/jax/experimental:pallas_tpu",
        "//third_party/py/pandas",
        "//xla/benchmarks/jax_microbenchmarks:jax_profiler_utils",
        "//xla/benchmarks/pallas_microbenchmarks:dense_matmul_lib",
        "@absl_py//absl/testing:absltest",
    ],
)

pytype_strict_library(
    name = "run_benchmarks_lib",
    testonly = True,
    srcs = ["run_benchmarks_lib.py"],
    deps = [
        ":benchmark_configs",
        ":results_utils",
        "//third_party/py/jax/experimental:pallas_tpu",
        "//third_party/py/pandas",
        "@absl_py//absl/flags",
        "@absl_py//absl/logging",
    ],
)

py_test(
    name = "run_benchmarks",
    timeout = "long",
    srcs = ["run_benchmarks.py"],
    tags = [
        # Benchmarks require arguments or TPU hardware.
        "notap",
    ],
    deps = [
        ":run_benchmarks_lib",
        "//learning/brain/research/jax:tpu_iss_support",
        "//learning/brain/research/jax:tpu_simulator_support",
        "//learning/brain/research/jax:tpu_support",
        "@absl_py//absl:app",
    ],
)

py_test(
    name = "run_benchmarks_test",
    srcs = ["run_benchmarks_test.py"],
    deps = [
        ":benchmark_configs",
        ":run_benchmarks_lib",
        "//third_party/py/jax/experimental:pallas_tpu",
        "//third_party/py/pandas",
        "//xla/benchmarks/core:benchmark",
        "//xla/benchmarks/jax_microbenchmarks:jax_profiler_utils",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:flagsaver",
    ],
)

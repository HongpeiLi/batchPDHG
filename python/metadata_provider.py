# Copyright 2026 Hongpei Li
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

"""Dependencies of batch-pdhg for scikit-build-core ([[tool.dynamic-metadata]] in pyproject.toml)."""

import os

# the CUDA libraries that libbatch_pdhg.so links, as NVIDIA pip wheels (the lower bounds of cuPDLPx)
CUDA_12 = [
    "nvidia-cuda-runtime-cu12>=12.4,<13",
    "nvidia-cublas-cu12>=12.4,<13",
    "nvidia-cusparse-cu12>=12.3,<13",
    "nvidia-nvjitlink-cu12>=12.4,<13",
]


def dynamic_metadata(settings, project):
    dependencies = ["numpy>=1.21", "scipy>=1.8"]
    cuda = os.environ.get("BATCH_PDHG_WHEEL_CUDA", "")
    if cuda.split(".")[0] == "12":
        dependencies += CUDA_12
    elif cuda:
        raise ValueError("BATCH_PDHG_WHEEL_CUDA must be empty or 12, got %r" % cuda)
    return {"dependencies": dependencies, "optional-dependencies": {"test": ["pytest>=7"]}}


def dynamic_wheel(settings):
    return {"dependencies": True}

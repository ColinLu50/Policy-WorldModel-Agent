# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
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

def __getattr__(name):
    """Lazy import for Ray workers that run in lightweight env-specific conda envs."""
    if name in ("EnvironmentManagerBase", "make_envs"):
        from agent_system.environments.env_manager import EnvironmentManagerBase, make_envs

        globals()["EnvironmentManagerBase"] = EnvironmentManagerBase
        globals()["make_envs"] = make_envs
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

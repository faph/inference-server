# Copyright 2023 J.P. Morgan Chase & Co.
# Copyright 2026 inference-server contributors
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
# the License. You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

"""
Batch Transform invocation strategies
"""

import enum


class BatchStrategy(enum.Enum):
    """
    Enumeration of Batch Transform invocation strategies

    Specifies the number of records to include in a mini-batch for an HTTP inference request. A record is a single unit
    of input data that inference can be made on. For example, a single line in a CSV file is a record.

    See:
    https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_CreateTransformJob.html#sagemaker-CreateTransformJob-request-BatchStrategy
    """

    #: Batch Transform job to invoke the model with a single record per request
    SINGLE_RECORD = "SingleRecord"
    #: Batch Transform job to invoke the model with multiple records per request
    MULTI_RECORD = "MultiRecord"

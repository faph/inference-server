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

"""Functions for testing **inference-server** plugins."""

import http
import io
import pathlib
from collections.abc import Callable
from types import ModuleType
from typing import Any, Protocol, TypeVar, overload

import botocore.response  # type: ignore[import-untyped]
import pluggy
import pytest
import werkzeug.test

import inference_server
from inference_server import _plugin

_DataT_contra = TypeVar("_DataT_contra", contravariant=True)
_PredictionT_co = TypeVar("_PredictionT_co", covariant=True)
_DataT = TypeVar("_DataT")
_PredictionT = TypeVar("_PredictionT")


class ImplementsSerialize(Protocol[_DataT_contra]):
    """Interface compatible with :class:`sagemaker.serializers.BaseSerializer`."""

    @property
    def CONTENT_TYPE(self) -> str:  # noqa: N802  # Follows the SageMaker serializer interface
        """The MIME type for the serialized data."""

    def serialize(self, data: _DataT_contra) -> bytes:
        """Return the serialized data."""


class ImplementsDeserialize(Protocol[_PredictionT_co]):
    """Interface compatible with :class:`sagemaker.deserializers.BaseDeserializer`."""

    @property
    def ACCEPT(self) -> tuple[str]:  # noqa: N802  # Follows the SageMaker deserializer interface
        """The content types that are supported by this deserializer."""

    def deserialize(self, stream: botocore.response.StreamingBody, content_type: str) -> _PredictionT_co:
        """Return the deserialized data."""


class _PassThroughSerializer:
    """Serialize bytes as bytes."""

    @property
    def CONTENT_TYPE(self) -> str:  # noqa: N802  # Follows the SageMaker serializer interface
        """The MIME type for the serialized data."""
        return "application/octet-stream"

    def serialize(self, data: bytes) -> bytes:  # pylint: disable=no-self-use  # Per SageMaker interface
        """Return the serialized data."""
        assert isinstance(data, bytes)
        return data


class _PassThroughDeserializer:
    """Deserialize bytes as bytes."""

    @property
    def ACCEPT(self) -> tuple[str]:  # noqa: N802  # Follows the SageMaker deserializer interface
        """The content types that are supported by this deserializer."""
        return ("application/octet-stream",)

    def deserialize(self, stream: "botocore.response.StreamingBody", content_type: str) -> bytes:
        """Return the deserialized data."""
        assert content_type in self.ACCEPT
        try:
            body: bytes = stream.read()
        finally:
            stream.close()
        return body


@overload
def predict(
    data: bytes,
    *,
    model_dir: pathlib.Path | None = None,
    serializer: None = None,
    deserializer: None = None,
) -> bytes: ...


@overload
def predict(
    data: _DataT,
    *,
    model_dir: pathlib.Path | None = None,
    serializer: ImplementsSerialize[_DataT],
    deserializer: None = None,
) -> bytes: ...


@overload
def predict(
    data: bytes,
    *,
    model_dir: pathlib.Path | None = None,
    serializer: None = None,
    deserializer: ImplementsDeserialize[_PredictionT],
) -> _PredictionT: ...


@overload
def predict(
    data: _DataT,
    *,
    model_dir: pathlib.Path | None = None,
    serializer: ImplementsSerialize[_DataT],
    deserializer: ImplementsDeserialize[_PredictionT],
) -> _PredictionT: ...


# The overloads above provide the public typing. The serializer is contravariant, so only ``Any`` accepts every
# ``ImplementsSerialize[_DataT]`` overload argument here, whereas the covariant deserializer can simply use ``object``.
def predict(
    data: object,
    *,
    model_dir: pathlib.Path | None = None,
    serializer: ImplementsSerialize[Any] | None = None,
    deserializer: ImplementsDeserialize[object] | None = None,
) -> object:
    """
    Invoke the model and return a prediction.

    :param data:         Model input data
    :param model_dir:    Optional pass a custom model directory to load the model from. Default is
                         :file:`/opt/ml/model/`.
    :param serializer:   Optional. A serializer for sending the data as bytes to the model server. Should be compatible
                         with :class:`sagemaker.serializers.BaseSerializer`. Default: bytes pass-through.
    :param deserializer: Optional. A deserializer for processing the prediction as sent by the model server. Should be
                         compatible with :class:`sagemaker.deserializers.BaseDeserializer`. Default: bytes pass-through.
    """
    active_serializer: ImplementsSerialize[Any] = serializer or _PassThroughSerializer()
    active_deserializer: ImplementsDeserialize[object] = deserializer or _PassThroughDeserializer()

    serialized_data = active_serializer.serialize(data)
    http_headers = {
        "Content-Type": active_serializer.CONTENT_TYPE,  # The serializer declares the content-type of the input data
        "Accept": ", ".join(active_deserializer.ACCEPT),  # The deserializer dictates the content-type of the prediction
    }
    prediction_response = post_invocations(model_dir=model_dir, data=serialized_data, headers=http_headers)
    prediction_stream = botocore.response.StreamingBody(
        raw_stream=io.BytesIO(prediction_response.data),
        content_length=prediction_response.content_length,
    )
    return active_deserializer.deserialize(prediction_stream, content_type=prediction_response.content_type)


def client() -> werkzeug.test.Client:
    """
    Return an HTTP test client for :mod:`inference_server`.

    The test client is simply a :class:`werkzeug.test.Client` instance which loads the **inference-server** WSGI app.
    Consult the :mod:`werkzeug` documentation for details how to use the test client.
    """
    return werkzeug.test.Client(inference_server.create_app())


def post_invocations(
    *,
    model_dir: pathlib.Path | None = None,
    **kwargs: Any,  # noqa: ANN401  # Passed through to werkzeug
) -> werkzeug.test.TestResponse:
    """
    Send an HTTP POST request to ``/invocations`` using a test HTTP client and return the response.

    This function should be used to verify an inference request using the full **inference-server** logic.

    :param model_dir: Optional pass a custom model directory to load the model from. Default is :file:`/opt/ml/model/`.
    :param kwargs:    Keyword arguments passed to :meth:`werkzeug.test.Client.post`
    """
    # pytest should be available when we are using inference_server.testing
    with pytest.MonkeyPatch.context() as monkeypatch:
        if model_dir:
            monkeypatch.setattr(inference_server, "_MODEL_DIR", str(model_dir))
        response = client().post("/invocations", **kwargs)

    assert response.status_code == http.HTTPStatus.OK
    return response


def plugin_manager() -> pluggy.PluginManager:
    """Return the plugin manager used by **inference-server**."""
    return _plugin.manager()


def plugin_is_registered(plugin: type[Any] | ModuleType) -> bool:
    """
    Return whether the given plugin is registered with :mod:`inference_server`.

    This validates whether a plugin entrypoint is defined in :file:`pyproject.toml` like this:

    .. code-block:: toml

       [project.entry-points.inference_server]
       my_plugin_name = "my_module_name"

    :param plugin: The plugin, typically a module containg the hook functions.
    """
    return plugin_manager().is_registered(plugin)


def hookimpl_is_valid(function: Callable[..., Any]) -> bool:
    """
    Return whether the given function is a valid implementation of an :mod:`inference_server` hook.

    :param function: The hook function to validate
    """
    try:
        hook = getattr(plugin_manager().hook, function.__name__)
    except AttributeError:
        return False
    return function in (impl.function for impl in hook.get_hookimpls())

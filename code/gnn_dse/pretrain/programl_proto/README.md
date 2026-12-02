Vendored `ProgramGraph` protobuf schema, used to parse the ProGraML Zenodo
dataflow corpus (`zenodo.org/record/4247595`) for Phase 1.5 pretraining.

Source: `github.com/ChrisCummins/ProGraML`, `programl/proto/program_graph.proto`
and `programl/third_party/tensorflow/features.proto`, Apache License 2.0
(see `LICENSE`). Compiled to `*_pb2.py` with `grpcio-tools`' `protoc`:

    python -m grpc_tools.protoc -I. --python_out=. \
        programl/proto/program_graph.proto \
        programl/third_party/tensorflow/features.proto

Not modified from upstream other than compilation.

import onnx
from collections import defaultdict

model = onnx.load("work_vit/vit_base_patch16_224_int8.onnx")

producer = {}
consumers = defaultdict(list)

for node in model.graph.node:
    for out in node.output:
        producer[out] = node
    for inp in node.input:
        consumers[inp].append(node)

for node in model.graph.node:
    if node.op_type != "MatMul":
        continue

    # 定位使用 [768,2304] QKV 权重的 MatMul
    is_qkv = False

    for inp in node.input:
        dq = producer.get(inp)
        if dq and dq.op_type == "DequantizeLinear":
            q = producer.get(dq.input[0])
            if q and q.op_type == "QuantizeLinear":
                if "onnx::MatMul_1014" in q.input:
                    is_qkv = True

    if not is_qkv:
        continue

    print("MatMul:", node.name)

    for i, inp in enumerate(node.input):
        p = producer.get(inp)
        print(f"Input {i} producer:", p.op_type if p else "Graph input")

    for out in node.output:
        print("Output consumers:", [
            n.op_type for n in consumers[out]
        ])

    break

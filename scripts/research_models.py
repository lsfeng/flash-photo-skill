O='depth-pro-2-s'
N='.onnx'
M=FileNotFoundError
F=str
import json,os,sys
from pathlib import Path as A
from types import SimpleNamespace as J
from unittest.mock import patch as K
import numpy as B
def T():return A(os.environ.get('PHOTO_LIGHT_HOME',A.home()/'.cache'/'flash-photo-research'))
def L():
	B=os.environ.get('PHOTO_LIGHT_ONNX_DIR');C=A(B)if B else A(__file__).resolve().parents[1]/'geometry-runtime'/'models';D=[C/(A+N)for A in(O,'dsine')]
	if all(A.is_file()for A in D):return C
	if B or any(A.exists()for A in D):raise M('请在同一目录准备 depth-pro-2-s.onnx 和 dsine.onnx。')
PYTORCH_CPU = "Upstream PyTorch CPU"
PYTORCH_MIXED = "Upstream PyTorch CPU (depth) + CUDA (DSINE)"
PYTORCH_CUDA = "Upstream PyTorch CUDA"
PYTORCH_PROVIDERS = (PYTORCH_CPU, PYTORCH_MIXED, PYTORCH_CUDA)

def inference_device(torch):
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def provider():
    if L():
        return "ONNX Runtime CPU"
    import torch
    return PYTORCH_CUDA if inference_device(torch).type == "cuda" else PYTORCH_CPU

def compatible_provider(recorded, active):
    return recorded == active or (
        recorded in PYTORCH_PROVIDERS
        and active in PYTORCH_PROVIDERS
    )
def network(name,threads):
	S='weights';P=threads;I=False;E=True;Q=L()
	if Q:import onnxruntime as R;G=R.SessionOptions();G.intra_op_num_threads=P;G.enable_cpu_mem_arena=I;return R.InferenceSession(F(Q/(name+N)),G,providers=['CPUExecutionProvider'])
	A=T()
	if not(A/S/'dsine.pt').is_file()or not(A/S/'model.safetensors').is_file():raise M('首次使用请按 README 运行 setup.cmd，或指定已有的两个 ONNX 模型。')
	import torch as B;B.set_num_threads(P)
	device = inference_device(B)
	if name==O:sys.path.insert(0,F(A/'upstream/depth/src'));from depth_pro_2.model import DepthPro2 as U;from safetensors.torch import load_file as V;H=json.loads((A/'weights/config.json').read_text(encoding='utf8'));C=U(**H,precision=B.float32);C.load_state_dict(V(F(A/'weights/model.safetensors')),strict=E)
	else:
		sys.path.insert(0,F(A/'upstream/dsine'));from models.dsine import v02 as D;H=J(NNET_encoder_B=5,NNET_decoder_NF=2048,NNET_decoder_BN=I,NNET_decoder_down=8,NNET_learned_upsampling=E,NNET_output_dim=3,NNET_feature_dim=64,NNET_hidden_dim=64,NRN_prop_ps=5,NRN_num_iter_train=5,NRN_num_iter_test=5,NRN_ray_relu=E);W,X=D.Encoder,D.get_pixel_coords
		def Y(*args, **kwargs):
			coords = X(*args, **kwargs)
			# DSINE stores this as a plain tensor rather than a registered buffer.
			return J(to=lambda _: coords.to(device))
		def Z(B,pretrained):return W(B=B,pretrained=I)
		with K.object(D,'get_pixel_coords',Y),K.object(D,'Encoder',Z):C=D.DSINE_v02(H)
		a=B.load(A/'weights/dsine.pt',map_location='cpu',weights_only=E)['model'];C.load_state_dict({A.removeprefix('module.'):B for(A,B)in a.items()},strict=E)
	C.to(device).eval()
	class b:
		def run(H,outputs,inputs):
			F='intrinsics';A=inputs
			with B.inference_mode():
				D=B.from_numpy(A['image']).to(device)
				if F in A:G=B.from_numpy(A[F]).to(device=device, copy=True);E=C(D,intrins=G,mode='test')[-1]
				elif device.type == 'cuda':
					# Keep depth convolutions in full FP32 rather than using cuDNN's TF32 default.
					cudnn = B.backends.cudnn
					with cudnn.flags(
						enabled=cudnn.enabled,
						benchmark=cudnn.benchmark,
						benchmark_limit=cudnn.benchmark_limit,
						deterministic=cudnn.deterministic,
						allow_tf32=False,
					):
						E = C(D)
				else:E=C(D)
				return[E.detach().cpu().numpy()]
	return b()

R=min
Q=int
P=range
from importlib.util import find_spec

import numpy as A
from PIL import Image as N,ImageCms as d
def O(a,b,x):B=A.clip((x-a)/(b-a),0,1);return B*B*(3-2*B)
def e(x):return A.where(x<.04045,x/12.92,((x+.055)/1.055)**2.4)
def A3(l,target):
	J='beam';I='dist';B,C=A.deg2rad([l['az'],l['el']]);E=A.array([A.sin(B)*A.cos(C),-A.sin(C),-A.cos(B)*A.cos(C)],A.float32);F=-E;G=A.array([A.cos(B),0,A.sin(B)],A.float32);K=A.cross(F,G);L=target+l[I]*E;M=l['size']*l[I];H=l.get('shape','rectangle')
	if H=='ring':D=[(.425*A.cos(B*A.pi/6),.425*A.sin(B*A.pi/6))for B in P(12)]
	elif H=='octagon':D=[(C*A.cos((D+.5)*2*A.pi/B),C*A.sin((D+.5)*2*A.pi/B))for(C,B)in[(.19,4),(.39,8)]for D in P(B)]
	else:D=[(B,A)for A in(-1/3,0,1/3)for B in(-1/3,0,1/3)]
	N=[L+M*(G*A+K*B*l['aspect'])for(A,B)in D];O=e(A.asarray([Q(l['color'][A:A+2],16)for A in(1,3,5)],A.float32)/255);return F,N,O,A.cos(A.deg2rad(l[J])),A.cos(A.deg2rad(l[J]*(1-l['edge']))),l['power']
def _save_png(image, path):
    image.save(path, compress_level=3, icc_profile=d.ImageCmsProfile(d.createProfile("sRGB")).tobytes())


def _render_cuda(torch, image, normals, depth, scale_x, scale_y, light_samples):
    device = torch.device("cuda")
    width, height = image.size
    depth = torch.as_tensor(depth, device=device)
    flat_depth = depth.flatten()
    x_ray = ((torch.arange(width, device=device, dtype=torch.float32) + .5) / width - .5) / scale_x
    lights = [
        (axis.tolist(), [sample.tolist() for sample in samples],
         torch.as_tensor(color, device=device), float(beam_start), float(beam_end), power)
        for axis, samples, color, beam_start, beam_end, power in light_samples
    ]

    def smoothstep(start, end, values):
        amount = ((values - start) / (end - start)).clamp(0, 1)
        return amount * amount * (3 - 2 * amount)

    result = N.new("RGB", image.size)
    for top in range(0, height, 384):
        bottom = min(top + 384, height)
        box = (0, top, width, bottom)
        surface_depth = depth[top:bottom]
        surface_x = surface_depth * x_ray
        y_ray = ((torch.arange(top, bottom, device=device, dtype=torch.float32) + .5) / height - .5) / scale_y
        surface_y = surface_depth * y_ray[:, None]
        normal = 1 - 2 * torch.as_tensor(A.array(normals.crop(box)), dtype=torch.float32, device=device) / 255
        normal /= torch.linalg.vector_norm(normal, dim=2, keepdim=True).clamp_min(1e-8)
        normal_x, normal_y, normal_z = normal.unbind(dim=2)
        light_rgb = torch.zeros_like(normal)
        for (axis_x, axis_y, axis_z), samples, color, beam_start, beam_end, power in lights:
            energy = torch.zeros_like(surface_depth)
            for sample_x, sample_y, sample_z in samples:
                dx = sample_x - surface_x
                dy = sample_y - surface_y
                dz = sample_z - surface_depth
                distance_sq = (dx * dx + dy * dy + dz * dz).clamp_min(1e-5)
                inverse_distance = 1 / distance_sq.sqrt()
                incidence = ((dx * normal_x + dy * normal_y + dz * normal_z) * inverse_distance).clamp_min(0)
                alignment = (-(dx * axis_x + dy * axis_y + dz * axis_z) * inverse_distance).clamp_min(0)
                shadow = torch.ones_like(surface_depth)
                # Keep the same five ray positions and nearest-depth lookup as the CPU renderer.
                for fraction in (1/36, 4/36, 9/36, 16/36, 25/36):
                    ray_depth = surface_depth + fraction * dz
                    denominator = ray_depth.clamp_min(.001)
                    projected_x = .5 + scale_x * (surface_x + fraction * dx) / denominator
                    projected_y = .5 + scale_y * (surface_y + fraction * dy) / denominator
                    visible = (
                        (ray_depth > .001)
                        & (projected_x >= 0) & (projected_x < 1)
                        & (projected_y >= 0) & (projected_y < 1)
                    )
                    rows = (projected_y * height).long().clamp_(0, height - 1)
                    columns = (projected_x * width).long().clamp_(0, width - 1)
                    occluder = flat_depth[rows * width + columns]
                    gap = ray_depth - occluder
                    attenuation = smoothstep(.009, .033, gap) * (1 - smoothstep(.13, .24, gap))
                    shadow = torch.minimum(shadow, torch.where(visible & (occluder > 0), 1 - .83 * attenuation, 1))
                falloff = (.65**2 / distance_sq).clamp_max(6)
                energy += incidence * smoothstep(beam_start, beam_end, alignment) * alignment * falloff * shadow
            energy *= power / len(samples)
            encoded = (65535 * energy / (1 + energy)).round() / 65535
            light_rgb += (encoded / (1 - encoded).clamp_min(.0001))[:, :, None] * color

        srgb = torch.as_tensor(A.array(image.crop(box)), dtype=torch.float32, device=device) / 255
        linear = torch.where(srgb < .04045, srgb / 12.92, ((srgb + .055) / 1.055)**2.4)
        headroom = 1 - linear.amax(dim=2, keepdim=True)
        added = linear * light_rgb
        lit = linear + added * headroom / (headroom + added.amax(dim=2, keepdim=True)).clamp_min(1e-6)
        srgb = torch.where(lit < .0031308, 12.92 * lit, 1.055 * lit**(1/2.4) - .055)
        pixels = (srgb.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        result.paste(N.fromarray(pixels), (0, top))
    return result


def render(im,normals,codes,bounds,focal,aim,lights,path):
	g=focal;f=bounds;c=True;B,C=im.size;h=A.array(codes.resize((B,C),N.Resampling.NEAREST));L=A.exp(A.linspace(f[1],f[0],65535,dtype=A.float32));L=A.concatenate(([A.float32(0)],L));D=L[h];del h,L;i,j=aim;k=R(B-1,Q(i*B));l=R(C-1,Q(j*C));m=D[max(0,l-5):l+6,max(0,k-5):k+6];n=m[m>0];A4=A.median(n)if len(n)else A.median(D[D>0]);D/=A4;S=g/B;T=g/C;A5=A.array([(i-.5)/S,(j-.5)/T,1],A.float32);A6=[A3(A,A5)for A in lights]
	if find_spec("torch") is not None:
		import torch
		if torch.cuda.is_available():
			try:
				with torch.inference_mode():
					output = _render_cuda(torch, im, normals, D, S, T, A6)
			except torch.OutOfMemoryError:
				print("显存不足，原尺寸补光改用 CPU。", flush=True)
			else:
				_save_png(output, path)
				return
	A7=((A.arange(B,dtype=A.float32)+.5)/B-.5)/S;o=N.new('RGB',(B,C))
	for G in P(0,C,96):
		U=R(C,G+96);p=0,G,B,U;E=D[G:U];q=E*A7;r=E*(((A.arange(G,U,dtype=A.float32)+.5)/C-.5)/T)[:,None];F=1-2*A.array(normals.crop(p),A.float32)/255;F/=A.maximum(A.linalg.norm(F,axis=2,keepdims=c),1e-08);s=A.zeros(F.shape,A.float32)
		for(V,t,A8,A9,AA,AB)in A6:
			M=A.zeros(E.shape,A.float32)
			for(AC,AD,AE)in t:
				H=AC-q;I=AD-r;J=AE-E;u=A.maximum(H*H+I*I+J*J,1e-05);v=1/A.sqrt(u);AF=A.maximum(0,(H*F[:,:,0]+I*F[:,:,1]+J*F[:,:,2])*v);w=A.maximum(0,-(H*V[0]+I*V[1]+J*V[2])*v);W=A.ones(E.shape,A.float32)
				for X in(1/36,4/36,9/36,16/36,25/36):Y=E+X*J;x=A.maximum(Y,.001);Z=.5+S*(q+X*H)/x;a=.5+T*(r+X*I)/x;AG=(Y>.001)&(Z>=0)&(Z<1)&(a>=0)&(a<1);y=D[A.clip((a*C).astype(A.int32),0,C-1),A.clip((Z*B).astype(A.int32),0,B-1)];z=Y-y;AH=O(.009,.033,z)*(1-O(.13,.24,z));W=A.minimum(W,A.where(AG&(y>0),1-.83*AH,1))
				M+=AF*O(A9,AA,w)*w*A.minimum(6.,.65**2/u)*W
			M*=AB/len(t);A0=A.rint(65535*M/(1+M))/65535;s+=(A0/A.maximum(1-A0,.0001))[:,:,None]*A8
		b=e(A.asarray(im.crop(p),A.float32)/255);A1=1-b.max(2,keepdims=c);A2=b*s;K=b+A2*A1/A.maximum(A1+A2.max(2,keepdims=c),1e-06);K=A.where(K<.0031308,K*12.92,1.055*K**(1/2.4)-.055);o.paste(N.fromarray(A.rint(K.clip(0,1)*255).astype(A.uint8)),(0,G))
	_save_png(o, path)

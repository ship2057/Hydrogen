import torch, time, h5s_v2_core as C
import torch.nn.functional as F
dev = torch.device('cuda'); g = torch.Generator(device=dev).manual_seed(0)
m = C.H5S2().to(dev); m.train(); m.use_ckpt = True; opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
for name, B, T in [('char_T6', 512, 6), ('char_T12', 512, 12), ('char_T20', 512, 20)]:
    b = C.sample_char(B, T, T, dev, g, fixed_lengths=torch.full((B,), T, dtype=torch.long))
    def run():
        with torch.autocast('cuda', dtype=torch.bfloat16): o = m.forward_char(b['chars'], b['target'], b['L'])
        loss = F.cross_entropy(o['count_logits'].float(), b['y']); opt.zero_grad(); loss.backward(); opt.step()
    for _ in range(2): run()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(6): run()
    torch.cuda.synchronize(); print(name, round((time.time() - t0) / 6 * 1000, 1), 'ms/step', flush=True)
for name, K, f in [('reg_K8', 8, 'reg'), ('reg_K16', 16, 'reg'), ('ir_K8', 8, 'ir')]:
    b = C.sample_reg(512, K, K, dev, g, fixed_K=K) if f == 'reg' else C.sample_ir(512, K, K, dev, g, fixed_K=K)
    def run2():
        with torch.autocast('cuda', dtype=torch.bfloat16):
            o = m.forward_reg(b['init'], b['prog'], b['K']) if f == 'reg' else m.forward_ir(b['ops'], b['args'], b['K'])
        if f == 'reg': loss = F.cross_entropy(o['reg_logits'].float().reshape(-1, 16), b['y'].reshape(-1))
        else: loss = F.cross_entropy(o['stack_logits'][:, 0].float(), b['stack'][:, 0])
        opt.zero_grad(); loss.backward(); opt.step()
    for _ in range(2): run2()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(6): run2()
    torch.cuda.synchronize(); print(name, round((time.time() - t0) / 6 * 1000, 1), 'ms/step', flush=True)
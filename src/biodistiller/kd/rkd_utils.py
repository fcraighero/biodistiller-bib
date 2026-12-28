import torch
import torch.nn.functional as F

def pdist(e, squared=False, eps=1e-12):
    e_square = e.pow(2).sum(dim=1)
    prod = e @ e.t()
    res = (e_square.unsqueeze(1) + e_square.unsqueeze(0) - 2 * prod).clamp(min=eps)

    if not squared:
        res = res.sqrt()

    res = res.clone()
    res[range(len(e)), range(len(e))] = 0
    return res

def rkdA_func(feats_s, feats_t):
    with torch.no_grad():
        td = (feats_t.unsqueeze(0) - feats_t.unsqueeze(1))
        norm_td = F.normalize(td, p=2, dim=2)
        t_angle = torch.bmm(norm_td, norm_td.transpose(1, 2)).view(-1)

    sd = (feats_s.unsqueeze(0) - feats_s.unsqueeze(1))
    norm_sd = F.normalize(sd, p=2, dim=2)
    s_angle = torch.bmm(norm_sd, norm_sd.transpose(1, 2)).view(-1)

    loss = F.smooth_l1_loss(s_angle, t_angle, reduction='elementwise_mean')
    return loss

def rkdD_func(feats_s, feats_t):
    with torch.no_grad():
        t_d = pdist(feats_t, squared=False)
        mean_td = t_d[t_d>0].mean()
        t_d = t_d / mean_td

    d = pdist(feats_s, squared=False)
    mean_d = d[d>0].mean()
    d = d / mean_d

    loss = F.smooth_l1_loss(d, t_d, reduction='elementwise_mean')
    return loss

def rkdAD_func(feats_s, feats_t):
    return rkdA_func(feats_s, feats_t) + rkdD_func(feats_s, feats_t)
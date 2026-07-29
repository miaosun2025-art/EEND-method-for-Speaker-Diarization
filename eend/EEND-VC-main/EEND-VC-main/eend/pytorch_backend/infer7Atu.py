# Copyright (c) 2021 Nippon Telegraph and Telephone corporation (NTT).
# All rights reserved

import os
import h5py
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from scipy.spatial import distance
import torch
from functools import partial
from eend.pytorch_backend.train import collate_fn_ns
from eend.pytorch_backend.models import fix_state_dict
from eend.pytorch_backend.models import TransformerDiarization
from eend.pytorch_backend.diarization_dataset import DiarizationDatasetFromWave
from eend import feature
from eend import kaldi_data
import torch.nn as nn
from torch import no_grad, optim
import torch.nn.functional as F
import time
from itertools import combinations
from CompositionalClustering.score_use import score, makeCombos, makeCombos3
from sklearn.decomposition import PCA
from scipy.spatial.distance import cdist
from CompositionalClustering.comb3_experiment import CKM3
import matplotlib.pyplot as plt
import librosa
import librosa.display
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
def _gen_chunk_indices(data_len, chunk_size):
    step = chunk_size
    start = 0
    while start < data_len:
        end = min(data_len, start + chunk_size)
        yield start, end
        start += step

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def get_cl_sil(args, acti, cls_num):
    n_chunks = len(acti)
    mean_acti = np.array([np.mean(acti[i], axis=0)
                         for i in range(n_chunks)]).flatten()
    n = args.num_speakers
    sil_spk_th = args.sil_spk_th

    cl_lst = []
    sil_lst = []
    for chunk_idx in range(n_chunks):
        if cls_num is not None:
            if args.num_speakers > cls_num:
                mean_acti_bi = np.array([mean_acti[n * chunk_idx + s_loc_idx]
                                        for s_loc_idx in range(n)])
                min_idx = np.argmin(mean_acti_bi)
                mean_acti[n * chunk_idx + min_idx] = 0.0

        for s_loc_idx in range(n):
            a = n * chunk_idx + (s_loc_idx + 0) % n
            b = n * chunk_idx + (s_loc_idx + 1) % n
            if mean_acti[a] > sil_spk_th and mean_acti[b] > sil_spk_th:
                cl_lst.append((a, b))
            else:
                if mean_acti[a] <= sil_spk_th:
                    sil_lst.append(a)

    return cl_lst, sil_lst
import torch.nn as nn
import torch.nn.functional as F
class G_net (nn.Module):
    def __init__ (self):
        super(G_net, self).__init__()
        self.linear1a = nn.Linear(32, 32)
        self.linear1b = nn.Linear(32, 32)

    def forward (self, X1, X2):
        linear1 = self.linear1a(X1) + self.linear1a(X2) + self.linear1b(X1*X2)
        return linear1
class DistLoss(nn.Module):
    def __init__(self, init, gPath):
        super(DistLoss, self).__init__()
        self.W = nn.Parameter(torch.tensor(init))
        self.combinations2 = torch.tensor(list(combinations(list(range(len(init))),2)))
        self.g_net = G_net().to(device)
        self.g_net.load_state_dict(torch.load(gPath, map_location=device))

    def forward(self, x):
        # generate compositional centroids: merge2
        comb2_a = self.W[self.combinations2.transpose(-2, -1)[0]]
        comb2_b = self.W[self.combinations2.transpose(-2, -1)[1]]
        merged2 = self.g_net(comb2_a, comb2_b)

        allCentroids = torch.cat([self.W, merged2], 0)

        assignment = torch.argmin(torch.cdist(F.normalize(x), F.normalize(allCentroids)), 1)
        assignCentroids = allCentroids[assignment]
        dists = torch.dist(F.normalize(assignCentroids), F.normalize(x))
        return dists, assignment


class Lstm(nn.Module):
    def __init__(self, model_dim=30):
        super(Lstm, self).__init__()
        self.lstm = nn.LSTM(model_dim, 256, 2, batch_first=True)
        self.outlayer = nn.Linear(256, 32)

    def forward(self, inputs, mask=None):
        out, _ = self.lstm(inputs)
        print(out.shape)
        # out = out[:, -1, :]
        out = self.outlayer(F.leaky_relu(out))
        return out
def clustering(args, svec, cls_num, ahc_dis_th, cl_lst, sil_lst,threshold=0.4):
    f_net = Lstm(32).to(device)
    f_path = "/media/nono/HIKVISION/checkpoints/comb3_f.pt"
    f_net.load_state_dict(torch.load(f_path, map_location=device))
    org_svec_len = len(svec)
    svec = np.delete(svec, sil_lst, 0)
    pca = PCA(n_components=0.93)  # 保留95%的方差
    svec_pca = pca.fit_transform(svec)
    distMat = distance.cdist(svec_pca, svec_pca, metric='euclidean')
    ###
    # distMat = distance.cdist(svec, svec, metric='euclidean')
    for cl in cl_lst:
        distMat[cl[0], cl[1]] = args.clink_dis
        distMat[cl[1], cl[0]] = args.clink_dis

    clusterer = AgglomerativeClustering(
        n_clusters=cls_num,
        affinity='precomputed',
        linkage='average',
        distance_threshold=ahc_dis_th)
    clusterer.fit(distMat)
    # x = clusterer.labels_
    if cls_num is not None:
        print("oracle n_clusters is known")
    else:
        print("oracle n_clusters is unknown")
        print("estimated n_clusters by constraind AHC: {}"
              .format(len(np.unique(clusterer.labels_))))
        cls_num = len(np.unique(clusterer.labels_))
    #
    svec = torch.as_tensor(svec).to_dense()
    a = len(svec)
    svec=svec.unsqueeze(0)
    print(svec.shape)
    data = svec.float().to(device).permute(1,0,2).contiguous().view(-1, 32)
    print(data.shape)
    # y = np.array([i for i in range(cls_num) for _ in range(svec)])
    # Step 3: 数据处理
    # 传递数据给模型进行处理，这里假设模型为f_net
    datas = []
    batch_size = 50
    for i in range(0, len(data), batch_size):
        subx = f_net(data[i:i + batch_size])
        datas.append(subx)
    x = torch.cat(datas, 0)
    print(x.shape)
#
#     # update cl_lst idx
#     _tbl = [i - sum(sil < i for sil in sil_lst) for i in range(org_svec_len)]
#     cl_lst = [(_tbl[_cl[0]], _tbl[_cl[1]]) for _cl in cl_lst]
#     ####

#     sil_lab = cls_num
#     insert_sil_lab = [sil_lab for i in range(len(sil_lst))]
#     insert_sil_lab_idx = [sil_lst[i] - i for i in range(len(sil_lst))]
#     print("insert_sil_lab : {}".format(insert_sil_lab))
#     print("insert_sil_lab_idx : {}".format(insert_sil_lab_idx))
#     clslab = np.insert(clusterer.labels_,
#                        insert_sil_lab_idx,
#                        insert_sil_lab).reshape(-1, args.num_speakers)
#     print("clslab : {}".format(clslab))
    clusterCombosMap, invClusterCombosMap = makeCombos3(3)
    # 使用预训练模型初始化 G_net
    g_net = G_net().to(device)
    g_path = "/media/nono/HIKVISION/checkpoints/comb3_g.pt"
    g_net =g_net.load_state_dict(torch.load(g_path, map_location=device))

    # 调用 CKM3 函数进行聚类
    print(x.data.cpu().numpy().shape)
    E = CKM3(y=10, x=x.data.cpu().numpy(), numClusters=cls_num, clusterCombos=clusterCombosMap, g_net=g_net)

    print(E.shape)

    print(cls_num)
    print(len(E))
    print(E[0])
    # 思路：需要求出数组的长度，并遍历，如果第一个数与后面的数相同则删除对应相同的数，以此遍历下去
    H = [E[0]]  # 将第一个元素添加到新数组中
    for i in range(1, len(E)):
        if E[i] != E[i - 1]:  # 如果当前元素与前一个元素不相等，则添加到新数组中
            H.append(E[i])
    print(H)
    print(len(H))
    print(a)
    if len(H)<a:
        H = np.pad(H, (0, a-len(H)))
        print(H)
    sil_lab = cls_num
    insert_sil_lab = [sil_lab for i in range(len(sil_lst))]
    insert_sil_lab_idx = [sil_lst[i] - i for i in range(len(sil_lst))]
    clslab = np.insert(H, insert_sil_lab_idx, insert_sil_lab).reshape(-1, args.num_speakers)
    print("clslab : {}".format(clslab))
    # clusterCombosE, _ = makeCombos(len(singleCentroids))
    # # print(iterCnt, loss, theScore)
    # # a=1
    #
    # ####
    return clslab, cls_num


def merge_act_max(act, i, j):
    for k in range(len(act)):
        act[k, i] = max(act[k, i], act[k, j])
        act[k, j] = 0.0
    return act


def merge_acti_clslab(args, acti, clslab, cls_num):
    sil_lab = cls_num
    print(len(clslab))
    print(cls_num)
    for i in range(len(clslab)):
        _lab = clslab[i].reshape(-1, 1)
        distM = distance.cdist(_lab, _lab, metric='euclidean').astype(np.int64)
        for j in range(len(distM)):
            distM[j][:j] = -1
        idx_lst = np.where(np.count_nonzero(distM == 0, axis=1) > 1)
        merge_done = []
        for j in idx_lst[0]:
            for k in (np.where(distM[j] == 0))[0]:
                if j != k and clslab[i, j] != sil_lab and k not in merge_done:
                    print("merge : (i, j, k) == ({}, {}, {})".format(i, j, k))
                    acti[i] = merge_act_max(acti[i], j, k)
                    clslab[i, k] = sil_lab
                    merge_done.append(j)

    return acti, clslab


def stitching(args, acti, clslab, cls_num):
    n_chunks = len(acti)
    s_loc = args.num_speakers
    sil_lab = cls_num
    s_tot = max(cls_num, s_loc-1)

    # Extend the max value of s_loc_idx to s_tot+1
    add_acti = []
    for chunk_idx in range(n_chunks):
        zeros = np.zeros((len(acti[chunk_idx]), s_tot+1))
        if s_tot+1 > s_loc:
            zeros[:, :-(s_tot+1-s_loc)] = acti[chunk_idx]
        else:
            zeros = acti[chunk_idx]
        add_acti.append(zeros)
    acti = np.array(add_acti,dtype=object)
    # acti = np.array(add_acti)


    out_chunks = []
    for chunk_idx in range(n_chunks):
        # Make sloci2lab_dct.
        # key: s_loc_idx
        # value: estimated label by clustering or sil_lab
        cls_set = set()
        for s_loc_idx in range(s_tot+1):
            cls_set.add(s_loc_idx)

        sloci2lab_dct = {}
        for s_loc_idx in range(s_tot+1):
            if s_loc_idx < s_loc:
                sloci2lab_dct[s_loc_idx] = clslab[chunk_idx][s_loc_idx]
                if clslab[chunk_idx][s_loc_idx] in cls_set:
                    cls_set.remove(clslab[chunk_idx][s_loc_idx])
                else:
                    if clslab[chunk_idx][s_loc_idx] != sil_lab:
                        raise ValueError
            else:
                sloci2lab_dct[s_loc_idx] = list(cls_set)[s_loc_idx-s_loc]

        # Sort by label value
        sloci2lab_lst = sorted(sloci2lab_dct.items(), key=lambda x: x[1])

        # Select sil_lab_idx
        sil_lab_idx = None
        for idx_lab in sloci2lab_lst:
            if idx_lab[1] == sil_lab:
                sil_lab_idx = idx_lab[0]
                break
        if sil_lab_idx is None:
            raise ValueError

        # Get swap_idx
        # [idx of label(0), idx of label(1), ..., idx of label(s_tot)]
        swap_idx = [sil_lab_idx for j in range(s_tot+1)]
        for lab in range(s_tot+1):
            for idx_lab in sloci2lab_lst:
                if lab == idx_lab[1]:
                    swap_idx[lab] = idx_lab[0]

        print("swap_idx {}".format(swap_idx))
        swap_acti = acti[chunk_idx][:, swap_idx]
        swap_acti = np.delete(swap_acti, sil_lab, 1)
        out_chunks.append(swap_acti)

    return out_chunks


def prepare_model_for_eval(args):
    in_size = feature.get_input_dim(
            args.frame_size,
            args.context_size,
            args.input_transform)
    model_parameter_dict = torch.load(args.model_file)['model']
    model_all_n_speakers =\
        fix_state_dict(model_parameter_dict)["embed.weight"].shape[0]
    net = TransformerDiarization(
           n_speakers=args.num_speakers,
           in_size=in_size,
           n_units=args.hidden_size,
           n_heads=args.transformer_encoder_n_heads,
           n_layers=args.transformer_encoder_n_layers,
           dropout_rate=0,
           all_n_speakers=model_all_n_speakers,
           d=args.spkv_dim)

    device = [device_id for device_id in range(torch.cuda.device_count())]
    net.load_state_dict(fix_state_dict(model_parameter_dict))
    net.eval()
    net = net.to("cuda")
    print('GPU device {} is used'.format(device))
    print('Prepared model')

    return net


def prediction(args, net, kaldi_obj, recid):
    acti_lst = []
    svec_lst = []
    # Prepare input features
    data, rate = kaldi_obj.load_wav(recid)
    Y = feature.stft(data, args.frame_size, args.frame_shift)
    Y = feature.transform(Y, transform_type=args.input_transform)
    Y = feature.splice(Y, context_size=args.context_size)
    Y = Y[::args.subsampling]

    with torch.no_grad():
        for start, end in _gen_chunk_indices(len(Y), args.chunk_size):
            if start > 0 and start + args.chunk_size > end:
                # Ensure last chunk size
                Y_chunked = torch.from_numpy(Y[end-args.chunk_size:end])
            else:
                Y_chunked = torch.from_numpy(Y[start:end])
            Y_chunked = Y_chunked.to('cuda')

            outputs = net.batch_estimate(torch.unsqueeze(Y_chunked, 0))
            ys = outputs[0]

            for i in range(args.num_speakers):
                spkivecs = outputs[i+1]
                svec_lst.append(spkivecs[0].cpu().detach().numpy())

            if start > 0 and start + args.chunk_size > end:
                # Ensure last chunk size
                ys = list(ys)
                ys[0] = ys[0][args.chunk_size-(end-start):args.chunk_size]

            acti = ys[0].cpu().detach().numpy()
            acti_lst.append(acti)

    acti_arr = np.array(acti_lst,dtype=object)
    # acti_arr = np.array(acti_lst)
    svec_arr = np.array(svec_lst)

    return acti_arr, svec_arr

def reduce_dimensionality(data, method='pca', n_components=2):
    if method == 'pca':
        reducer = PCA(n_components=n_components)
    elif method == 'tsne':
        reducer = TSNE(n_components=n_components)
    else:
        raise ValueError("未知的方法: {}".format(method))
    reduced_data = reducer.fit_transform(data)
    return reduced_data
def plot_clusters(data, labels, title, filepath):
    plt.figure(figsize=(10, 4))

    # 归一化标签数据
    norm = plt.Normalize(vmin=min(labels), vmax=max(labels))
    normalized_labels = norm(labels)

    scatter = plt.scatter(data[:, 0], data[:, 1], c=normalized_labels, cmap='viridis', alpha=0.6)
    plt.colorbar(scatter)
    plt.title(title)
    plt.xlabel('Component 1')
    plt.ylabel('Component 2')
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()
def plot_spectrogram(data, title, filepath):
    plt.figure(figsize=(10, 4))
    plt.imshow(data.T, aspect='auto', origin='lower')
    plt.title(title)
    plt.xlabel('Time/s')
    plt.ylabel('Frequency/hz')
    plt.colorbar(format='%+2.0f dB')
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()
def infer(args):
    plt.rcParams.update({
        'font.family': 'Times New Roman',
        'font.size': 12  # 六号字体
    })
    # Prepare model
    net = prepare_model_for_eval(args)

    kaldi_obj = kaldi_data.KaldiData(args.data_dir)
    for recid in kaldi_obj.wavs:
        print("recid : {}".format(recid))
        # prediction
        acti, svec = prediction(args, net, kaldi_obj, recid)
        n_chunks = len(acti)
        # initialize clustering setting
        cls_num = None
        ahc_dis_th = args.ahc_dis_th
        if args.est_nspk == 0:
            filtered_segments = kaldi_obj.segments[recid]
            cls_num = len(np.unique(
                [kaldi_obj.utt2spk[seg['utt']] for seg in filtered_segments]
                ).tolist())
            ahc_dis_th = None
        # Get cannot-link index list and silence index list
        cl_lst, sil_lst = get_cl_sil(args, acti, cls_num)

        n_samples = n_chunks * args.num_speakers - len(sil_lst)
        min_n_samples = 2

        if cls_num is not None:
            min_n_samples = cls_num
        outdata_before = np.vstack(acti)
        reduced_data_before = reduce_dimensionality(outdata_before)
        # plot_clusters(reduced_data_before, np.zeros(reduced_data_before.shape[0]), 'Data Distribution Before Clustering',
        #               os.path.join(args.out_dir, recid + '_before.png'))
        if n_samples >= min_n_samples:
            # clustering (if cls_num is None, update cls_num)
            clslab, cls_num =\
                 clustering(args, svec, cls_num, ahc_dis_th, cl_lst, sil_lst)
            # merge
            acti, clslab = merge_acti_clslab(args, acti, clslab, cls_num)
            # stitching
            out_chunks = stitching(args, acti, clslab, cls_num)
        else:
            out_chunks = acti
        outdata = np.vstack(out_chunks)
        outdata=outdata.astype(float)
        print('矩阵a的行:', outdata.shape[0])
        print('矩阵a的列:', outdata.shape[1])
        reduced_data_after = reduce_dimensionality(outdata)
        plot_clusters(reduced_data_after, np.zeros(reduced_data_after.shape[0]), 'Data Distribution After Clustering',
                      os.path.join(args.out_dir, recid + '_after1.png'))
        plot_spectrogram(outdata, 'Spectrogram After Speaker Diarization',
                         os.path.join(args.out_dir, recid + '_after2.png'))
        # Saving the resuts
        outfname = recid + '.h5'
        outpath = os.path.join(args.out_dir, outfname)


        with h5py.File(outpath, 'w') as wf:
            # 'T_hat': key
            wf.create_dataset('T_hat', data=outdata)


def save_spkv_lab(args):
    # Prepare data
    data_set = DiarizationDatasetFromWave(
        args.data_dir,
        chunk_size=args.chunk_size,
        context_size=args.context_size,
        input_transform=args.input_transform,
        frame_size=args.frame_size,
        frame_shift=args.frame_shift,
        subsampling=args.subsampling,
        rate=args.sampling_rate,
        n_speakers=args.num_speakers,
        )

    # Prepare model
    net = prepare_model_for_eval(args)

    # Inference and saving filtered data (spkvec_lab.npz)
    with torch.no_grad():
        all_outputs = []
        all_labels = []

        # Exclude samples that exceed args.num_speakers speakers in a chunk
        data_loader = torch.utils.data.DataLoader(
                data_set, batch_size=8, shuffle=False,
                collate_fn=partial(
                    collate_fn_ns,
                    n_speakers=args.num_speakers,
                    spkidx_tbl=None))

        for batch_data in data_loader:
            # batch_data: (xs, ts, ss, ns, ilens)
            for chunk_data in list(zip(*batch_data)):
                # chunk_data: (x, t, s, n, ilen)
                Y_chunked = torch.from_numpy(chunk_data[0]).to('cuda')
                t_chunked = torch.from_numpy(chunk_data[1]).to('cuda')

                outputs = net.batch_estimate_with_perm(
                        torch.unsqueeze(Y_chunked, 0),
                        torch.unsqueeze(t_chunked, 0))
                sigma = outputs[args.num_speakers+1][0]
                t_chunked_t = t_chunked.transpose(1, 0)

                for i in range(args.num_speakers):
                    # Exclude samples corresponding to silent speaker
                    if torch.sum(t_chunked_t[sigma[i]]) > 0:
                        vec = outputs[i+1][0].cpu().detach().numpy()
                        lab = chunk_data[2][sigma[i]]
                        all_outputs.append(vec)
                        all_labels.append(lab.item())

        orgdata_all_n_speakers = data_set.get_allnspk()
        # Generate spkidx_tbl to convert speaker ID
        spkidx_tbl = np.array([-1 for i in range(orgdata_all_n_speakers)])
        for i, idx in enumerate(list(set(all_labels))):
            spkidx_tbl[idx] = i
        # In this line, if speaker_tbl[_idx] == -1, the speaker whose
        # original speaker ID is _idx is excluded for training

        print("number of speakers in the original data: {}"
              .format(orgdata_all_n_speakers))
        print("number of speakers in the filtered data: {}"
              .format(len(set(all_labels))))

        emb_npz_path = args.out_dir + '/spkvec_lab'
        np.savez(emb_npz_path,
                 np.array(all_outputs),
                 np.array(all_labels),
                 spkidx_tbl)
        print("Saved {}".format(emb_npz_path + '.npz'))

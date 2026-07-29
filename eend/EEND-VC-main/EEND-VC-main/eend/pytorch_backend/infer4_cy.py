# Copyright (c) 2021 Nippon Telegraph and Telephone corporation (NTT).
# All rights reserved

import os
import h5py
import numpy as np
from sklearn.cluster import AgglomerativeClustering
import scipy
from scipy.cluster import vq
from scipy.spatial import distance
from scipy.linalg import eigh
import torch
from functools import partial
from eend.pytorch_backend.train import collate_fn_ns
from eend.pytorch_backend.models import fix_state_dict
from eend.pytorch_backend.models import TransformerDiarization
from eend.pytorch_backend.diarization_dataset import DiarizationDatasetFromWave
from eend import feature
from eend import kaldi_data

from sklearn.cluster import k_means
from sklearn_extra.cluster import KMedoids

from scipy.spatial.distance import cdist

def _gen_chunk_indices(data_len, chunk_size):
    step = chunk_size
    start = 0
    while start < data_len:
        end = min(data_len, start + chunk_size)
        yield start, end
        start += step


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

def cluster(args,svec,cls_num, cl_lst, sil_lst, p=.1, min_num_spks=1, max_num_spks=18):
    org_svec_len = len(svec)
    svec = np.delete(svec, sil_lst, 0)  # 记录输入svec的长度为org_svec_len，然后从svec中删除sil_lst中的索引对应的行。从嵌入向量中删除指定的沉默向量
    _tbl = [i - sum(sil < i for sil in sil_lst) for i in range(org_svec_len)]
    cl_lst = [(_tbl[_cl[0]], _tbl[_cl[1]]) for _cl in cl_lst]
#####


#####
    def canopy(data, T1, T2):
        canopies = []
        data_idx = list(range(len(data)))
        while len(data_idx) > 0:
            canopy_center = data[np.random.choice(data_idx)]
            canopy_points = [canopy_center]
            data_idx.remove(canopy_center)
            for point in data_idx[:]:
                if cdist(np.expand_dims(point, axis=0), np.expand_dims(canopy_center, axis=0)) < T1:
                    canopy_points.append(point)
                    data_idx.remove(point)
            canopies.append(canopy_points)
            for point in canopy_points[:]:
                if cdist(np.expand_dims(point, axis=0), np.expand_dims(canopy_center, axis=0)) < T2:
                    canopy_points.remove(point)
        return canopies
    # Define utility functions
    def cosine_similarity(M):
        M = M / np.linalg.norm(M, axis=1, keepdims=True)
        return 0.5 * (1.0 + np.dot(M, M.T))
#计算嵌入向量之间的余弦相似度矩阵。它通过将每个向量归一化为单位向量，然后计算向量之间的点积来计算余弦相似度
    def prune(M, p):
        m = M.shape[0]
        if m < 28:
            n = max(m - 4, 2)
        else:
            n = int((1.0 - p) * m)

        for i in range(m):
            indexes = np.argsort(M[i, :])
            low_indexes, high_indexes = indexes[0:n], indexes[n:m]
            M[i, low_indexes] = 0.0
            M[i, high_indexes] = 1.0
        return 0.5 * (M + M.T)
#使用阈值p对相似度矩阵进行修剪，将相似度较低的部分置为0，较高的部分置为1
    def laplacian(M):
        M[np.diag_indices(M.shape[0])] = 0.0
        D = np.diag(np.sum(np.abs(M), axis=1))
        return D - M
#这是一个计算拉普拉斯矩阵的辅助函数laplacian。它首先将矩阵对角线上的元素置为0，然后计算度矩阵D，最后返回拉普拉斯矩阵D - M。
    def spectral(M, num_spks, min_num_spks, max_num_spks):
        eig_values, eig_vectors = eigh(M)
        num_spks = num_spks if num_spks is not None \
            else np.argmax(np.diff(eig_values[:max_num_spks + 1])) + 1
        num_spks = max(num_spks, min_num_spks)
        return eig_vectors[:, :num_spks],num_spks
#这是一个计算谱嵌入的辅助函数spectral。它首先对拉普拉斯矩阵进行特征值分解，得到协方差矩阵的特征值和特征向量。然后根据给定的聚类数目num_spks或根据特征值差分找到最佳聚类数目，选取相应数量的特征向量作为谱嵌入。
    def kmeans(data):  #kmean算法聚类
        k = data.shape[1]  #音频里的说话人数
        # centroids, labels = scipy.cluster.vq.kmeans2(data, k, minit='++')
        _, labels, _ = k_means(data, k, random_state=None, n_init=10)
        return labels
#####
    def pam(data):
        k = data.shape[1]  # 音频中的说话人数
        kmedoids = KMedoids(n_clusters=k, random_state=None, n_init=10)
        kmedoids.fit(data)
        labels = kmedoids.labels_
        return labels

    def kmeans_plus_plus(data, k):
        # 从数据中随机选择第一个聚类中心点
        centroids = [data[np.random.choice(len(data))]]
        labels = []

        while len(centroids) < k:
            # 计算每个数据点到最近聚类中心点的距离
            distances = np.min(cdist(data, centroids), axis=1)
            # 根据距离的概率分布选择下一个聚类中心点
            probs = distances / np.sum(distances)
            new_centroid_index = np.random.choice(len(data), p=probs)
            centroids.append(data[new_centroid_index])

        # 分配每个数据点到最近的聚类中心点，得到标签
        labels = np.argmin(cdist(data, centroids), axis=1)

        return labels
#####
#一个使用K-means算法进行聚类的辅助函数kmeans。它首先确定聚类数目k为特征向量的维度，然后使用scikit-learn库中的k_means函数对特征向量进行聚类，得到聚类标签labels
    # Fallback for trivial cases
    if len(svec) <= 2:
        return [0] * len(svec)

    # Compute similarity matrix
    similarity_matrix = cosine_similarity(np.array(svec))
    # similarity_matrix = cosine_similarity(np.array(svec))
    # Prune matrix with p interval
    pruned_similarity_matrix = prune(similarity_matrix, p)
    # Compute Laplacian
    laplacian_matrix = laplacian(pruned_similarity_matrix)
    # Compute spectral embeddings
    spectral_embeddings,cls_num = spectral(laplacian_matrix, cls_num,
                                   min_num_spks, max_num_spks)
    # Assign class labels
    sil_lab = cls_num
    insert_sil_lab = [sil_lab for i in range(len(sil_lst))]
    insert_sil_lab_idx = [sil_lst[i] - i for i in range(len(sil_lst))]
    T1 = 0.5  # Canopy parameter
    T2 = 0.2
    canopies = canopy(spectral_embeddings, T1, T2)
    labels = []
    for canopy_points in canopies:
        canopy_data = np.array(canopy_points)
        canopy_labels = kmeans(canopy_data)
        labels.extend(canopy_labels)
    clslab = np.insert(labels, insert_sil_lab_idx, insert_sil_lab).reshape(-1, args.num_speakers)


    return clslab, cls_num

def clustering(args, svec, cls_num, ahc_dis_th, cl_lst, sil_lst):
    org_svec_len = len(svec)
    svec = np.delete(svec, sil_lst, 0)

    # update cl_lst idx
    _tbl = [i - sum(sil < i for sil in sil_lst) for i in range(org_svec_len)]
    cl_lst = [(_tbl[_cl[0]], _tbl[_cl[1]]) for _cl in cl_lst]

    distMat = distance.cdist(svec, svec, metric='euclidean')
    for cl in cl_lst:
        distMat[cl[0], cl[1]] = args.clink_dis
        distMat[cl[1], cl[0]] = args.clink_dis

    clusterer = AgglomerativeClustering(
            n_clusters=cls_num,
            affinity='precomputed',
            linkage='average',
            distance_threshold=ahc_dis_th)
    clusterer.fit(distMat)

    if cls_num is not None:
        print("oracle n_clusters is known")
    else:
        print("oracle n_clusters is unknown")
        print("estimated n_clusters by constraind AHC: {}"
              .format(len(np.unique(clusterer.labels_))))
        cls_num = len(np.unique(clusterer.labels_))

    sil_lab = cls_num
    insert_sil_lab = [sil_lab for i in range(len(sil_lst))]
    insert_sil_lab_idx = [sil_lst[i] - i for i in range(len(sil_lst))]
    print("insert_sil_lab : {}".format(insert_sil_lab))
    print("insert_sil_lab_idx : {}".format(insert_sil_lab_idx))
    clslab = np.insert(clusterer.labels_,
                       insert_sil_lab_idx,
                       insert_sil_lab).reshape(-1, args.num_speakers)
    print("clslab : {}".format(clslab))

    return clslab, cls_num


def merge_act_max(act, i, j):
    for k in range(len(act)):
        act[k, i] = max(act[k, i], act[k, j])
        act[k, j] = 0.0
    return act


def merge_acti_clslab(args, acti, clslab, cls_num):
    sil_lab = cls_num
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


def infer(args):
    # Prepare model
    net = prepare_model_for_eval(args)

    kaldi_obj = kaldi_data.KaldiData(args.data_dir)
    for recid in kaldi_obj.wavs:
        print("recid : {}".format(recid))
        # prediction
        acti, svec = prediction(args, net, kaldi_obj, recid)
        n_chunks = len(acti)
#####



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

        if n_samples >= min_n_samples:
            # clustering (if cls_num is None, update cls_num)
            clslab, cls_num = \
                 cluster(args , svec,cls_num, cl_lst, sil_lst)
                # clustering(args, svec, cls_num, ahc_dis_th, cl_lst, sil_lst)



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

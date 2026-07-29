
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
from scipy.linalg import eigh
from sklearn.cluster import k_means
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


def get_cl_sil(args, acti, cls_num):
    n_chunks = len(acti)  # 获取激活值的数量，即分块的数量
    mean_acti = np.array([np.mean(acti[i], axis=0)  #计算每个分块的激活值的均值，并将结果展平为一维数组。
                         for i in range(n_chunks)]).flatten()
    n = args.num_speakers   #获取预期的说话人数量
    sil_spk_th = args.sil_spk_th  # 从参数中获取沉默说话人的阈值。

    cl_lst = []
    sil_lst = []
    for chunk_idx in range(n_chunks):   #对每个分块进行循环处理
        if cls_num is not None:
            if args.num_speakers > cls_num:  #如果预期的说话人数量大于聚类数量
                mean_acti_bi = np.array([mean_acti[n * chunk_idx + s_loc_idx]
                                        for s_loc_idx in range(n)])   #获取当前分块的说话人均值激活值
                min_idx = np.argmin(mean_acti_bi)   #找到均值最小的说话人的索引。
                mean_acti[n * chunk_idx + min_idx] = 0.0   #将最小均值的说话人的激活值设为零，以便排除在聚类中。

        for s_loc_idx in range(n):   #对每个说话人的本地索引进行循环处理。
            a = n * chunk_idx + (s_loc_idx + 0) % n   #计算相邻说话人 a 的全局索引
            b = n * chunk_idx + (s_loc_idx + 1) % n   #计算相邻说话人 b 的全局索引
            if mean_acti[a] > sil_spk_th and mean_acti[b] > sil_spk_th:
                cl_lst.append((a, b))   #如果相邻说话人 a 和 b 的均值激活值都大于沉默说话人的阈值。
            else:
                if mean_acti[a] <= sil_spk_th:#如果其中一个说话人的均值激活值小于或等于沉默说话人的阈值。
                    sil_lst.append(a)

    return cl_lst, sil_lst


def clustering(args, svec, cls_num, ahc_dis_th, cl_lst, sil_lst):
    org_svec_len = len(svec)
    svec = np.delete(svec, sil_lst, 0)#记录输入svec的长度为org_svec_len，然后从svec中删除sil_lst中的索引对应的行。从嵌入向量中删除指定的沉默向量

    # update cl_lst idx根据sil_lst的索引调整cl_lst中的索引值。
    _tbl = [i - sum(sil < i for sil in sil_lst) for i in range(org_svec_len)]
    cl_lst = [(_tbl[_cl[0]], _tbl[_cl[1]]) for _cl in cl_lst]

    distMat = distance.cdist(svec, svec, metric='euclidean')#计算svec中向量之间的欧氏距离，并把cl_lst对应的行列设置为args.clink_dis。
    for cl in cl_lst:    #对于每个在cl_lst中的聚类，将它们的距离设置为args.clink_dis，表示它们之间的距离超过一个阈值。
        distMat[cl[0], cl[1]] = args.clink_dis
        distMat[cl[1], cl[0]] = args.clink_dis

    clusterer = AgglomerativeClustering(
            n_clusters=cls_num,    #聚类的数量，这里设置为 cls_num。
            affinity='precomputed',  #表示输入是预先计算的距离矩阵。
            linkage='average',
            distance_threshold=ahc_dis_th)   #使用凝聚层次聚类算法，通过预先计算的相似性矩阵distMat对向量进行聚类。
    clusterer.fit(distMat)

    if cls_num is not None:
        print("oracle n_clusters is known")
    else:
        print("oracle n_clusters is unknown")#如果cls_num不为None，说明聚类的数量已知，打印"oracle n_clusters is known"。
        print("estimated n_clusters by constraind AHC: {}" #否则，打印"oracle n_clusters is unknown"，并通过约束凝聚层次聚类法估计聚类的数量，并将结果赋给cls_num。
              .format(len(np.unique(clusterer.labels_))))
        cls_num = len(np.unique(clusterer.labels_))

    sil_lab = cls_num
    insert_sil_lab = [sil_lab for i in range(len(sil_lst))] #将cls_num赋给sil_lab，创建一个与sil_lst长度相同的列表insert_sil_lab，并将sil_lab的值填充到其中。
    insert_sil_lab_idx = [sil_lst[i] - i for i in range(len(sil_lst))]
    print("insert_sil_lab : {}".format(insert_sil_lab))
    print("insert_sil_lab_idx : {}".format(insert_sil_lab_idx)) #创建一个与sil_lst长度相同的列表insert_sil_lab_idx，其中的值是对应索引减去其在列表中的位置。
    clslab = np.insert(clusterer.labels_,
                       insert_sil_lab_idx,
                       insert_sil_lab).reshape(-1, args.num_speakers)#将clslab定义为将insert_sil_lab插入到clusterer.labels_的对应索引位置，然后重新整形为形状为(args.num_speakers, -1)的数组。
    print("clslab : {}".format(clslab))

    return clslab, cls_num


def cluster(svec, p=.01, num_spks=None, min_num_spks=1, max_num_spks=20):
    org_svec_len = len(svec)
    svec = np.delete(svec, sil_lst, 0)  # 记录输入svec的长度为org_svec_len，然后从svec中删除sil_lst中的索引对应的行。从嵌入向量中删除指定的沉默向量
    _tbl = [i - sum(sil < i for sil in sil_lst) for i in range(org_svec_len)]
    cl_lst = [(_tbl[_cl[0]], _tbl[_cl[1]]) for _cl in cl_lst]
    # Define utility functions
    def cosine_similarity(M):
        M = M / np.linalg.norm(M, axis=1, keepdims=True)
        return 0.5 * (1.0 + np.dot(M, M.T))
#计算嵌入向量之间的余弦相似度矩阵。它通过将每个向量归一化为单位向量，然后计算向量之间的点积来计算余弦相似度
    def prune(M, p):
        m = M.shape[0]
        if m < 1000:
            n = max(m - 10, 2)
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
        eig_values, eig_vectors = scipy.linalg.eigh(M)
        num_spks = num_spks if num_spks is not None \
            else np.argmax(np.diff(eig_values[:max_num_spks + 1])) + 1
        num_spks = max(num_spks, min_num_spks)
        return eig_vectors[:, :num_spks],num_spks
#这是一个计算谱嵌入的辅助函数spectral。它首先对拉普拉斯矩阵进行特征值分解，得到协方差矩阵的特征值和特征向量。然后根据给定的聚类数目num_spks或根据特征值差分找到最佳聚类数目，选取相应数量的特征向量作为谱嵌入。
    def kmeans(data):  #kmean算法聚类
        k = data.shape[1]  #音频里的说话人数
        #centroids, labels = scipy.cluster.vq.kmeans2(data, k, minit='++')
        _, labels, _ = k_means(data, k, random_state=None, n_init=10)
        return labels
#一个使用K-means算法进行聚类的辅助函数kmeans。它首先确定聚类数目k为特征向量的维度，然后使用scikit-learn库中的k_means函数对特征向量进行聚类，得到聚类标签labels
    # Fallback for trivial cases
    if len(svec) <= 2:
        return [0] * len(svec)

    # Compute similarity matrix
    similarity_matrix = cosine_similarity(np.array(svec))
    # Prune matrix with p interval
    pruned_similarity_matrix = prune(similarity_matrix, p)
    # Compute Laplacian
    laplacian_matrix = laplacian(pruned_similarity_matrix)
    # Compute spectral embeddings
    spectral_embeddings,cls_num = spectral(laplacian_matrix, num_spks,
                                   min_num_spks, max_num_spks)
    # Assign class labels
    clslab = kmeans(spectral_embeddings)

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
    acti = np.array(add_acti)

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
    #初始化两个空列表，用于存储激活值（acti）和说话人向量（svec）的结果
    # Prepare input features
    data, rate = kaldi_obj.load_wav(recid)
    Y = feature.stft(data, args.frame_size, args.frame_shift)  #对音频数据进行短时傅里叶变换，得到频谱表示 Y。
    Y = feature.transform(Y, transform_type=args.input_transform) #根据指定的输入变换类型，对频谱数据进行变换。
    Y = feature.splice(Y, context_size=args.context_size) #对处理后的频谱数据进行拼接，增加上下文信息。
    Y = Y[::args.subsampling]  #根据指定的子采样率对频谱数据进行下采样。

    with torch.no_grad():
        for start, end in _gen_chunk_indices(len(Y), args.chunk_size):  #对音频数据进行分块处理，使用 _gen_chunk_indices 函数生成分块的起始和结束索引。
            if start > 0 and start + args.chunk_size > end:#如果当前块的起始索引大于零且结束索引超过数据长度。
                # Ensure last chunk size
                Y_chunked = torch.from_numpy(Y[end-args.chunk_size:end])  #将数据切片为最后一个块的大小。
            else:
                Y_chunked = torch.from_numpy(Y[start:end]) #将数据切片为当前块的大小。
            Y_chunked = Y_chunked.to('cuda')

            outputs = net.batch_estimate(torch.unsqueeze(Y_chunked, 0)) #使用神经网络 net 对当前块的数据进行推理，得到输出结果。
            ys = outputs[0]  # 从输出结果中获取模型对音频数据的预测激活值

            for i in range(args.num_speakers):#对每个说话人进行循环。
                spkivecs = outputs[i+1]
                svec_lst.append(spkivecs[0].cpu().detach().numpy()) #将说话人向量转移到 CPU 并添加到列表中。

            if start > 0 and start + args.chunk_size > end:   #如果当前块的起始索引大于零且结束索引超过数据长度。
                # Ensure last chunk size
                ys = list(ys)   #将激活值转换为列表
                ys[0] = ys[0][args.chunk_size-(end-start):args.chunk_size]   #仅保留最后一个块的激活值。

            acti = ys[0].cpu().detach().numpy()
            acti_lst.append(acti)

    acti_arr = np.array(acti_lst)
    svec_arr = np.array(svec_lst)

    return acti_arr, svec_arr


#这段代码的作用是通过神经网络对音频数据进行分块推理，得到激活值和说话人向量。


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
# def plot_spectrogram(data, sr, title, filepath):
#     plt.figure(figsize=(10, 4))
#     S = librosa.feature.melspectrogram(y=data, sr=sr, n_mels=128)
#     S_dB = librosa.power_to_db(S, ref=np.max)
#     librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel')
#     plt.colorbar(format='%+2.0f dB')
#     plt.title(title)
#     plt.tight_layout()
#     plt.savefig(filepath)
#     plt.close()
def infer(args):
    plt.rcParams.update({
        'font.family': 'Times New Roman',
        'font.size': 12  # 六号字体
    })
    # Prepare model
    net = prepare_model_for_eval(args)  #使用 prepare_model_for_eval 函数加载训练好的模型用于推理。net 是加载好的神经网络模型。

    kaldi_obj = kaldi_data.KaldiData(args.data_dir) #创建 KaldiData 类的对象 kaldi_obj，用于加载Kaldi数据目录
    for recid in kaldi_obj.wavs:  #对Kaldi数据目录中的每个音频进行迭代。
        print("recid : {}".format(recid))

        # 提取原始音频数据
        # original_data, sr = kaldi_obj.load_wav(recid)

        # 绘制原始音频数据的语谱图
        # plot_spectrogram(original_data, sr, '原始音频数据的语谱图',
        #                  os.path.join(args.out_dir, recid + '_original.png'))
        # original_data = kaldi_obj.load_wav(recid)

        # #绘制原始音频数据的频谱图
        # plot_spectrogram(original_data, '原始音频数据的频谱图',
        #                  os.path.join(args.out_dir, recid + '_original.png'))
        # # prediction
        acti, svec = prediction(args, net, kaldi_obj, recid) #对当前音频进行预测，得到激活值 acti 和说话人向量 svec。
        n_chunks = len(acti) #获取激活值的块数。
        # initialize clustering setting
        cls_num = None
        ahc_dis_th = args.ahc_dis_th  # 获取 Agglomerative Hierarchical Clustering (AHC) 的距离阈值。
        if args.est_nspk == 0:  #如果指定了 args.est_nspk 为 0，表示需要估计说话人数量。
            filtered_segments = kaldi_obj.segments[recid]  #获取当前音频的过滤后的片段。
            cls_num = len(np.unique(
                [kaldi_obj.utt2spk[seg['utt']] for seg in filtered_segments]
                ).tolist())   #通过过滤后的片段估计说话人数量。
            ahc_dis_th = None   # 由于说话人数量未知，将 AHC 距离阈值设为 None。
        # Get cannot-link index list and silence index list
        cl_lst, sil_lst = get_cl_sil(args, acti, cls_num) #获取不能链接（cannot-link）的索引列表和静音（silence）的索引列表。

        n_samples = n_chunks * args.num_speakers - len(sil_lst)  # 计算有效样本的数量，去除静音的样本。
        min_n_samples = 2
        if cls_num is not None:
            min_n_samples = cls_num   #将最小样本数量设为说话人数量。
        # outdata_before = np.vstack(acti)

        # plot_spectrogram(outdata_before, 'Spectrogram Before Speaker Diarization',
        #                  os.path.join(args.out_dir, recid + '_before.png'))
        # reduced_data_before = reduce_dimensionality(outdata_before)
        outdata_before = np.vstack(acti)
        reduced_data_before = reduce_dimensionality(outdata_before)
        plot_clusters(reduced_data_before, np.zeros(reduced_data_before.shape[0]), 'Data Distribution Before Clustering',
                      os.path.join(args.out_dir, recid + '_before.png'))
        if n_samples >= min_n_samples:
            # clustering (if cls_num is None, update cls_num)
            clslab, cls_num =\
                 clustering(args, svec, cls_num, ahc_dis_th, cl_lst, sil_lst)  #进行聚类，得到聚类标签,和最终的聚类数量。
            # merge
            acti, clslab = merge_acti_clslab(args, acti, clslab, cls_num)  #合并激活值和聚类标签。
            # stitching
            out_chunks = stitching(args, acti, clslab, cls_num)  #对合并后的结果进行拼接。
        else:
            out_chunks = acti   #将激活值作为最终结果。

        outdata = np.vstack(out_chunks)   #将拼接后的结果堆叠为一个数组。

        outdata = outdata.astype(float)
        plot_spectrogram(outdata, 'Spectrogram After Speaker Diarization',
                         os.path.join(args.out_dir, recid + '_after1.png'))
        # reduced_data_after = reduce_dimensionality(outdata)
        # plot_clusters(reduced_data_after, np.zeros(reduced_data_after.shape[0]), 'Data Distribution After Clustering',
        #               os.path.join(args.out_dir, recid + '_after2.png'))

        # Saving the resuts
        outfname = recid + '.h5'   #构造输出文件名
        outpath = os.path.join(args.out_dir, outfname)  #构造输出文件的完整路径。
        with h5py.File(outpath, 'w') as wf:   #使用 h5py 库创建一个 HDF5 文件，用于保存结果。
            # 'T_hat': key
            wf.create_dataset('T_hat', data=outdata)
#这段代码的主要作用是对音频数据进行模型预测，然后根据聚类结果进行后处理，并将最终结果保存为 HDF5 文件。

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

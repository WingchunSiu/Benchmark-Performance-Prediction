"""Concise Chinese account of measured pilot results."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    test = json.loads((ROOT / 'test_results.json').read_text())
    fit = json.loads((ROOT / 'fit_results.json').read_text())
    integrity = json.loads((ROOT / 'integrity_checks.json').read_text())
    methods = test['methods']
    delta = test['comparisons']['future_minus_outcome']
    lo, hi = delta['question_bootstrap_ci95']
    verdict = ('这一小规模独立测试支持蒸馏方案优于只用对错标签；是否超出平滑和校准，仍需看相应对照。' if hi < 0 else
               '这一小规模独立测试没有支持采用当前蒸馏方案，它显著差于只用对错标签。' if lo > 0 else
               '这一小规模独立测试尚未确认蒸馏优于只用对错标签，差值的区间包含零。')
    lines = ['# Qwen3 生成前成功率预测：初步实验', '',
             '研究问题：训练时利用模型完整解答产生的额外监督，能否改善不生成推理的成功率预测？', '',
             '模型为固定的 Qwen3-8B，bf16 thinking，最多生成 16,384 tokens。主数据来自 MMLU-Pro；构造了相互分离的 256 道训练题、64 道验证题、128 道测试题，分别每题采样 2、2、4 次，共 1,152 条正式解答。题目和选项是输入，正确选项标注与数据集提供的解析不输入 solver。', '',
             f"测试实际参考答案通过率为 {test['success_rate']:.2%}。这不是官方 MMLU-Pro benchmark 分数，而是该固定 solver/prompt/预算下的自建预测数据集。", '',
             f"本轮冻结了 8B 主模型。学生读取第 24 层的题目侧状态，经训练集 PCA128，再训练带 GELU 的 MLP；每个头有 {fit['head_parameters_per_seed']:,} 个参数，三个种子取平均。没有替换原词表 softmax，也没有微调 8B 权重。在线预测只需题目 prefill 和预测头，不生成解答。", '',
             '教师从解答后的内部状态预测该回答是否被参考答案接受；以题目分组的五折 cross-fitting 生成训练信号。学生比较只用对错、标签平滑、对错加教师监督、纯教师监督；另有常数、文本和线性 probe。教师本身可以有条件偏差，不能把它的分数直接当作真实成功率。', '',
             '| 生成前预测方法 | 原始 Brier ↓ | 统一校准后 Brier ↓ | 原始 AUROC ↑ |',
             '|---|---:|---:|---:|']
    names = [('constant', '训练集平均成功率'), ('tfidf', 'TF-IDF 文本基线'), ('linear', '内部状态线性 probe'),
             ('outcome', 'MLP：只用对错'), ('smoothing', 'MLP：标签平滑'), ('future', 'MLP：对错＋未来教师'),
             ('teacher_only', 'MLP：纯教师监督')]
    for key, label in names:
        m = methods[key]
        lines.append(f"| {label} | {m['brier']:.4f} | {methods[key+'_calibrated']['brier']:.4f} | {m['auroc']:.3f} |")
    lines += ['', f"蒸馏减去对错监督的 Brier 差值为 {delta['difference']:+.4f}，按题目 bootstrap 的探索性 95% 区间为 [{lo:+.4f}, {hi:+.4f}]。{verdict}", '',
              f"预测本身有初步排序信号：对错监督的 AUROC 为 {methods['outcome']['auroc']:.3f}。其 Brier 相对常数基线的改善区间仍包含零，因此尚不能据此确认稳定的实际收益，更不能说明自身表示具有独特优势。", '',
              f"重复采样估计的不可约 rollout Brier 约为 {test['noise_floor_diagnostic']['estimated_irreducible_rollout_brier']:.4f}，远低于当前预测误差；这提示当前误差并非主要来自回答的抽样随机性，但不证明这个下限能用廉价计算达到。解答后的教师 Brier 为 {test['post_teacher_after_generation']['brier']:.4f}，它已看过回答，不能算生成前方法。", '',
              f"仅看四次都正常完成的 {test['completed_only_diagnostic']['all_four_completed_questions']} 道题，对错头和蒸馏头的 Brier 分别为 {test['completed_only_diagnostic']['methods']['outcome']['brier']:.4f}、{test['completed_only_diagnostic']['methods']['future']['brier']:.4f}；差异仍很小。", '',
              '这些区间固定已经训练的预测器，未覆盖训练数据、调参和随机初始化带来的全部不确定性，也未做多重比较校正。完整对照差值见 [英文详细报告](REPORT.md)。', '',
              '![独立测试 Brier](figures/brier.png)', '',
              '独立 scout 发现，MATH 难题样本的通过率约 92%，而 Omni-MATH 约 41% 的回答触及长度上限，因此本轮采用跨学科的 MMLU-Pro。任务选择先于正式预测器拟合；scout 不参与训练。', '',
              '有一个可核查的数据质量发现：验证题271把“周期”和“行数”列为两个选项，只接受后者，Qwen 两次都选前者。[RSC 对周期表的说明](https://edu.rsc.org/cpd/the-periodic-table/3010823.article)支持两者在该题中的等价性。本轮保留原始标签；该个例不代表整个 benchmark 的错误比例。故严格目标是参考评分器的接受概率。', '',
              '下一轮建议先做两个受控改变：增加独立训练题，比较数据量曲线；在相同标签下比较冻结预测头与 LoRA，并分别采用对错监督和未来教师监督。LoRA 更新预测器副本，目标 solver 保持固定，避免训练时偷偷改变预测对象。为下一轮预留新的确认性测试，当前测试只用于本轮结论。', '',
              f"记录的成功 GPU 工作约 {(integrity['recorded_generation_seconds']+integrity['recorded_feature_job_seconds'])/60:.1f} H100 分钟，含 scout；这不是 Modal 账单，启动、空闲、传输等开销另计。原始回答、token、训练权重、数据划分与完整性检查均已保存。", '',
              '完整方法与复现：[README](README.md)、[protocol](protocol.json)、[详细结果](test_results.json)。']
    (ROOT / 'RESULTS_ZH.md').write_text('\n'.join(lines) + '\n')
    print(str(ROOT / 'RESULTS_ZH.md'))


if __name__ == '__main__':
    main()

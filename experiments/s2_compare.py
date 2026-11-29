# coding: utf-8
"""
[옵티마이저 비교] 4개 트랙의 '각자 최선' 결과를 같은 기준으로 비교          담당: 팀장

각 트랙의 3) confirm 결과(results/<옵티마이저>/<옵티마이저>_confirm.csv, seed 3개)를 읽어
val 정확도 평균 ± 표준편차로 순위를 매기고 판정한다.
  ★ 최고  : val 평균이 가장 높음
  비슷함  : 최고와의 차이 < max(0.5%p, 두 표준편차의 합) → 우연 범위 안. 더 단순하거나 빠른 쪽을 골라도 합리적
  낮음    : 그보다 차이가 큼
기준값(<옵티마이저>_baseline.csv = 교재 기본 학습률, 과제 4번 설정)도 함께 읽어 '튜닝으로 얼마나 올랐는지'를 보인다.
confirm 결과가 아직 없는 트랙은 기준값으로 대신 비교하고 '기준값(튜닝 전)'이라고 표시한다.
실행: experiments 폴더에서  python s2_compare.py   → results/compare/compare_optimizers.csv·png
"""
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))  # 저장소 최상위 폴더 (common, data)

import numpy as np
import matplotlib.pyplot as plt
import team_common as S


# ===== 설정 (팀장) =====
OPTIMIZERS = ['sgd', 'momentum', 'adagrad', 'adam']
# 트랙별 '채택한 설정'의 confirm 파일 (적지 않으면 <옵티마이저>_confirm.csv)
#   Momentum(유민): 채택 = BN off, lr 0.01 → momentum_confirm_lr0.01.csv
#   momentum_confirm.csv 는 마지막에 돌린 BN on 확인 결과로 덮여 있음 (momentum_confirm_bn_lr0.01.csv 와 같은 내용)
CONFIRM_FILE = {'momentum': 'momentum_confirm_lr0.01.csv'}
MIN_DIFF = 0.005                    # 0.5%p 보다 작은 차이는 '비슷함' (val 12,000장의 오차가 약 ±0.3%p)
QUICK = False                       # True: quick_ 결과 파일로 코드만 확인
# =======================


def summarize(filename):
    """confirm 형식 csv(seed 여러 개)를 평균 ± 표준편차로 요약한다. 파일이 없으면 None"""
    if not os.path.exists(os.path.join(S.result_dir(filename), filename)):
        return None
    rows = S.read_csv(filename)
    vals = np.array([r['val_acc'] for r in rows])
    return {
        'file': filename,
        'val_mean': vals.mean(),
        'val_std': vals.std(ddof=1) if len(vals) > 1 else 0.0,
        'train_mean': np.mean([r['train_acc'] for r in rows]),
        'gap_mean': np.mean([r['gap'] for r in rows]),
        'sec_mean': np.mean([r['sec'] for r in rows]),
        'lr': rows[0]['lr'], 'weight_decay': rows[0]['weight_decay'],
        'optimizer_param': rows[0]['optimizer_param'], 'hidden': rows[0]['hidden'],
        'seeds': len(rows), 'epochs': rows[0]['epochs'],
        'val_curve': np.mean([S.curve(r['val_curve']) for r in rows], axis=0),
    }


# 1. 각 트랙의 기준값과 confirm 결과 읽기 ==========
prefix = 'quick_' if QUICK else ''
summary = []
for optimizer in OPTIMIZERS:
    base = summarize(prefix + '%s_baseline.csv' % optimizer)
    best = summarize(prefix + CONFIRM_FILE.get(optimizer, '%s_confirm.csv' % optimizer))
    stage, stage_en = '튜닝 후', 'tuned'
    if best is None:
        print("(아직 없음) %s_confirm → 담당자가 STEP = 'confirm' 까지 실행하고 PR 해야 함" % optimizer)
        if base is None:
            continue
        best, stage, stage_en = dict(base), '기준값(튜닝 전)', 'baseline only'
    best.update(optimizer=optimizer, stage=stage, stage_en=stage_en, base=base)
    summary.append(best)
if not summary:
    sys.exit("비교할 결과가 없습니다.")

# 공정한 비교인지 확인: 구조·epoch 가 모두 같아야 한다
if len(set((s['hidden'], s['epochs']) for s in summary)) > 1:
    print("⚠ 트랙마다 구조나 epoch 가 다릅니다 → 공정한 비교가 아님. team_common.py 조건을 맞춰 다시 confirm")


# 2. 순위와 판정 ==========
summary.sort(key=lambda s: s['val_mean'], reverse=True)
top = summary[0]
for s in summary:
    if s is top:
        s['verdict'] = '★ 최고'
    else:
        diff = top['val_mean'] - s['val_mean']
        s['verdict'] = '비슷함' if diff < max(MIN_DIFF, top['val_std'] + s['val_std']) else '낮음'
    s['gain'] = s['val_mean'] - s['base']['val_mean'] if s['base'] else float('nan')

print("=========== Optimizer Comparison (각자 최선끼리, seed %d개 평균) ===========" % top['seeds'])
print("| 순위 | 옵티마이저 | 단계 | val 정확도 | 기준값 대비 | train | gap | 학습률 | 가중치 감소 | 판정 |")
print("|---|---|---|---|---|---|---|---|---|---|")
for i, s in enumerate(summary):
    print("| %d | %s | %s | %.4f ± %.4f | %+.2f%%p | %.4f | %.4f | %.3g | %.2e | %s |"
          % (i + 1, s['optimizer'], s['stage'], s['val_mean'], s['val_std'], s['gain'] * 100,
             s['train_mean'], s['gap_mean'], s['lr'], s['weight_decay'], s['verdict']))
print("→ 제안: %s (lr %.3g, weight decay %.2e). '비슷함'이 있으면 더 빠르거나 gap 이 작은 쪽도 근거와 함께 고려"
      % (top['optimizer'], top['lr'], top['weight_decay']))

S.save_csv('compare_optimizers.csv',
           [{'rank': i + 1, 'optimizer': s['optimizer'], 'stage': s['stage'], 'verdict': s['verdict'],
             'val_mean': round(s['val_mean'], 4), 'val_std': round(s['val_std'], 4),
             'baseline_val_mean': round(s['base']['val_mean'], 4) if s['base'] else '',
             'baseline_val_std': round(s['base']['val_std'], 4) if s['base'] else '',
             'gain': round(s['gain'], 4) if s['base'] else '',
             'train_mean': round(s['train_mean'], 4), 'gap_mean': round(s['gap_mean'], 4),
             'sec_mean': round(s['sec_mean'], 1), 'lr': s['lr'], 'weight_decay': s['weight_decay'],
             'optimizer_param': s['optimizer_param'], 'hidden': s['hidden'], 'seeds': s['seeds'],
             'epochs': s['epochs'], 'file': s['file']}
            for i, s in enumerate(summary)], QUICK)


# 3. 그래프: 평균 ± 표준편차 (기준값 = 빈 점, 각자 최선 = 채운 점) + 평균 학습 곡선 ==========
order = [s for name in OPTIMIZERS for s in summary if s['optimizer'] == name]   # 옵티마이저 순서 고정
plt.figure(figsize=(11, 4))
plt.subplot(1, 2, 1)
for i, s in enumerate(order):
    if s['base'] and s['stage_en'] == 'tuned':
        plt.errorbar(i - 0.1, s['base']['val_mean'], yerr=s['base']['val_std'], fmt='o', mfc='white',
                     color='gray', capsize=4, label='baseline' if i == 0 else None)
    plt.errorbar(i + 0.1, s['val_mean'], yerr=s['val_std'], fmt='o', color='C0', capsize=4,
                 label='best of each track' if i == 0 else None)
plt.xticks(range(len(order)), ['%s\n(%s)' % (s['optimizer'], s['stage_en']) for s in order])
plt.ylabel("val acc (mean ± std)")
plt.title("baseline vs best of each optimizer")
plt.grid(axis='y', alpha=0.3)
plt.legend(loc='lower right')

plt.subplot(1, 2, 2)
for s in order:
    plt.plot(np.arange(len(s['val_curve'])), s['val_curve'], label='%s (%s)' % (s['optimizer'], s['stage_en']))
plt.xlabel("epochs")
plt.ylabel("val acc (mean of seeds)")
plt.ylim(0, 1.0)
plt.legend(loc='lower right')
plt.title("learning curve")
S.save_fig('compare_optimizers.png', QUICK)
plt.show()

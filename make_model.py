import matplotlib; matplotlib.use('Agg')   # no pop-up windows, figures are saved to figures/
import os, glob, json, time, warnings, joblib
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import loguniform
from sklearn.base import clone, BaseEstimator, RegressorMixin
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import (LinearRegression, RidgeCV, LassoCV, ElasticNetCV, Ridge, Lasso, ElasticNet)
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.metrics import (mean_squared_error, r2_score, f1_score, precision_score, recall_score,
                             roc_auc_score, average_precision_score, roc_curve)
warnings.filterwarnings('ignore')
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40)
SEED = 42
np.random.seed(SEED)
os.makedirs('figures', exist_ok=True)
print('Libraries ready')

FILE = 'Karnataka_Rainfall_Prepared_Member1.csv'
try:
    from google.colab import files
    if not os.path.exists(FILE):
        FILE = list(files.upload().keys())[0]
except ImportError:
    if not os.path.exists(FILE):
        FILE = glob.glob('Karnataka*.csv')[0]

raw = pd.read_csv(FILE, parse_dates=['Date'])
rain = 'Mean_Station_Daily_Rainfall_mm'
if 'District_Std' not in raw.columns:
    raw['District_Std'] = raw['District'].replace({'Belgaum': 'Belagavi'})
if 'Flag_Suspect_Above_1000mm' not in raw.columns:
    raw['Flag_Suspect_Above_1000mm'] = raw[rain] > 1000

data_sens = raw[~raw['Flag_Suspect_Above_1000mm']].copy()
print('All rows:', len(raw), '| data_sens rows:', len(data_sens))

COASTAL = ['Dakshin Kannada', 'Udupi', 'Uttara Kannada', 'Kodagu', 'Shivamogga', 'Chikkamagaluru']

def build_features(d):
    d = d.copy()
    d['Log_Rain'] = np.log(d[rain])
    out = []
    for name, g in d.sort_values('Date').groupby('District'):
        g = g.drop_duplicates('Date').set_index('Date').asfreq('D')
        g['District'] = name
        g['District_Std'] = g['District_Std'].ffill().bfill()
        past = g['Log_Rain'].shift(1)
        g['Lag1'] = past
        g['Mean7'] = past.rolling(7, min_periods=1).mean()
        g['Count7'] = past.rolling(7, min_periods=1).count()
        g['Stations_Lag1'] = g['Stations_Reporting'].shift(1)
        out.append(g.reset_index())
    f = pd.concat(out, ignore_index=True)
    f = f[f['Log_Rain'].notna()].copy()
    f['Coastal'] = f['District_Std'].isin(COASTAL).astype(int)
    f['Month'] = f['Date'].dt.month
    f['Month_sin'] = np.sin(2 * np.pi * f['Month'] / 12)
    f['Month_cos'] = np.cos(2 * np.pi * f['Month'] / 12)
    f['Year'] = f['Date'].dt.year
    return f

full = build_features(data_sens)
print('Rows with features built:', len(full))

CANDIDATES = ['Lag1', 'Mean7', 'Count7', 'Stations_Lag1', 'Coastal', 'Month_sin', 'Month_cos']
full = full.dropna(subset=CANDIDATES).copy()

train_hist = full[full['Year'] <= 2024].groupby('District')['Log_Rain'].median()
full['Dist_Median'] = full['District'].map(train_hist)
full = full.dropna(subset=['Dist_Median'])
CANDIDATES = CANDIDATES + ['Dist_Median']

FINAL_FEATS = ['Lag1', 'Mean7', 'Month_sin', 'Month_cos', 'Dist_Median']   # from Member A

train = full[full['Year'] <= 2024].copy()
test  = full[full['Year'] == 2025].copy()
X_tr, y_tr = train[CANDIDATES], train['Log_Rain']
X_te, y_te = test[CANDIDATES],  test['Log_Rain']
folds = list(GroupKFold(5).split(X_tr, y_tr, groups=train['District']))

print('Train rows:', len(train), '| Test rows:', len(test))

for d in (train, test):
    d['Over24'] = d['Station_Days_over_24_records']

SETS = {
 'SLR-explanatory': ['Stations_Reporting'],
 'SLR-forecast':    ['Lag1'],
 'MLR-explanatory': ['Stations_Reporting','Lag1','Coastal','Month_sin','Month_cos','Over24'],
 'MLR-forecast':    FINAL_FEATS,
}

def score(y, p):
    return dict(R2=r2_score(y, p), RMSE=mean_squared_error(y, p) ** .5,
                MAE_log=np.mean(abs(y - p)), MAE_mm=np.mean(abs(np.exp(y) - np.exp(p))))

EXPL = SETS['MLR-explanatory']
print('Districts in train:', train['District'].nunique(), '| test rows by year:', test['Year'].unique())
print('Folds (validation districts per fold):', [train.iloc[v]['District'].nunique() for _, v in folds])

class Copy(BaseEstimator, RegressorMixin):          # naive baseline: predict the single input column
    def fit(self, X, y): return self
    def predict(self, X): return np.asarray(X).ravel()

def linear(kind):                                    # same estimators as Member 2
    est = {'OLS': LinearRegression(),
           'Ridge': RidgeCV(alphas=np.logspace(-3, 3, 50), cv=folds),
           'LASSO': LassoCV(alphas=np.logspace(-6, 0, 50), cv=folds, max_iter=20000),
           'ElasticNet': ElasticNetCV(l1_ratio=[.2, .5, .8], alphas=np.logspace(-6, 0, 50), cv=folds, max_iter=20000)}[kind]
    return make_pipeline(StandardScaler(), est)

def freeze(p):                                       # plain estimator with the CV-chosen hyper-parameters
    e = p[-1]
    plain = {'LinearRegression': LinearRegression(), 'RidgeCV': Ridge(alpha=getattr(e, 'alpha_', 1)),
             'LassoCV': Lasso(alpha=getattr(e, 'alpha_', 1), max_iter=20000),
             'ElasticNetCV': ElasticNet(alpha=getattr(e, 'alpha_', 1), l1_ratio=getattr(e, 'l1_ratio_', .5), max_iter=20000)}
    return make_pipeline(StandardScaler(), plain[type(e).__name__])

REG = {}                                             # model name -> estimator, feature list, family
def register(name, est, feats, family): REG[name] = dict(est=est, feats=list(feats), family=family)

for s in ['SLR-explanatory', 'SLR-forecast']:
    register(s, LinearRegression(), SETS[s], 'Linear')
for s in ['MLR-explanatory', 'MLR-forecast']:
    for k in ['OLS', 'Ridge', 'LASSO', 'ElasticNet']:
        register(f'{s} | {k}', freeze(linear(k).fit(train[SETS[s]], y_tr)), SETS[s], 'Linear')
register('Naive: yesterday (Lag1)', Copy(), ['Lag1'], 'Baseline')
register('Naive: district median', Copy(), ['Dist_Median'], 'Baseline')
print(len(REG), 'linear / baseline models registered')

FEATSETS = {'forecast': CANDIDATES, 'explanatory': CANDIDATES + ['Stations_Reporting', 'Over24']}
SPACES = {
  'RF':  (RandomForestRegressor(random_state=SEED, n_jobs=1),
          {'n_estimators': [100, 200, 300], 'max_depth': [6, 8, 12, 16, None], 'min_samples_leaf': [3, 5, 10, 20, 40],
           'max_features': [0.4, 0.6, 0.8, 1.0]}, 12),
  'GB':  (HistGradientBoostingRegressor(random_state=SEED),
          {'learning_rate': loguniform(0.01, 0.2), 'max_depth': [2, 3, 4, 6, None], 'max_leaf_nodes': [8, 15, 31],
           'min_samples_leaf': [20, 50, 100, 200], 'l2_regularization': loguniform(1e-3, 10), 'max_iter': [100, 200, 300]}, 20),
  'KNN': (make_pipeline(StandardScaler(), KNeighborsRegressor()),
          {'kneighborsregressor__n_neighbors': [10, 20, 40, 80, 120, 160], 'kneighborsregressor__weights': ['uniform', 'distance'],
           'kneighborsregressor__p': [1, 2]}, 10),
}
tune_rows, t0 = [], time.time()
for fs, feats in FEATSETS.items():
    for k, (est, space, n_iter) in SPACES.items():
        rs = RandomizedSearchCV(est, space, n_iter=n_iter, cv=folds, scoring='neg_root_mean_squared_error',
                                random_state=SEED, n_jobs=-1).fit(train[feats], y_tr)
        register(f'{k} | {fs}', rs.best_estimator_, feats, 'ML')
        tune_rows.append({'Model': f'{k} | {fs}', 'Search iters': n_iter, 'Best CV RMSE (log)': -rs.best_score_,
                          'Best params': {p.split('__')[-1]: (round(v, 4) if isinstance(v, float) else v) for p, v in rs.best_params_.items()}})
        print(f'{k:>3} | {fs:<11} done  CV RMSE {-rs.best_score_:.4f}  ({time.time() - t0:.0f}s)')
tuning = pd.DataFrame(tune_rows)
pd.set_option('display.max_colwidth', 120); print(); print(tuning.round(4).to_string(index=False))
tuning.to_csv('tuning_results.csv', index=False)

P = {}
for name, r in REG.items():
    P[name] = r['est'].fit(train[r['feats']], y_tr).predict(test[r['feats']])

# cross-check against Member 2's shared file (if present)
if os.path.exists('linear_predictions_test.csv'):
    shared = pd.read_csv('linear_predictions_test.csv')
    for s in SETS:
        ours = P[s if s.startswith('SLR') else f'{s} | OLS']
        print(f'{s:<16} max |difference| vs Member 2 file: {np.abs(ours - shared[s].values).max():.2e}')
else:
    print('linear_predictions_test.csv not found, skipping cross-check')

pd.DataFrame(P).assign(actual=y_te.values, District=test['District'].values, Date=test['Date'].values) \
  .to_csv('predictions_test_all.csv', index=False)
print('Saved predictions_test_all.csv with', len(P), 'model columns')

rmse = lambda y, p: float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
OOF, FOLD = {}, {}
for name, r in REG.items():
    oof = np.full(len(train), np.nan)
    for tr_i, va_i in folds:
        m = clone(r['est']).fit(train[r['feats']].iloc[tr_i], y_tr.iloc[tr_i])
        oof[va_i] = m.predict(train[r['feats']].iloc[va_i])
    OOF[name] = oof
    FOLD[name] = [rmse(y_tr.iloc[v], oof[v]) for _, v in folds]

fold_tbl = pd.DataFrame(FOLD, index=[f'Fold {i+1}' for i in range(len(folds))]).T
fold_tbl['Mean'], fold_tbl['SD'], fold_tbl['Worst'] = fold_tbl.mean(axis=1), fold_tbl.iloc[:, :5].std(axis=1), fold_tbl.iloc[:, :5].max(axis=1)
sq = pd.DataFrame({n: (y_tr.values - o) ** 2 for n, o in OOF.items()}); sq['District'] = train['District'].values
dist_cv = sq.groupby('District').mean().pow(.5)               # district x model RMSE (out-of-fold)
fold_tbl.round(4).to_csv('cv_by_fold.csv'); dist_cv.round(4).to_csv('cv_by_district.csv')
print('CV RMSE (log) by fold, sorted by mean:'); print(fold_tbl.sort_values('Mean').round(3).to_string())

key = ['MLR-forecast | OLS', 'RF | forecast', 'GB | forecast', 'KNN | forecast']
ordr = dist_cv[key].mean(axis=1).sort_values().index
fig, ax = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={'width_ratios': [1, 1.1]})
fold_tbl.loc[key, [f'Fold {i+1}' for i in range(5)]].T.plot(ax=ax[0], marker='o')
ax[0].set_ylabel('Out-of-fold RMSE (log)'); ax[0].set_title('(a) CV RMSE by fold'); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
im = ax[1].imshow(dist_cv.loc[ordr, key].values, aspect='auto', cmap='YlOrRd')
ax[1].set_yticks(range(len(ordr))); ax[1].set_yticklabels(ordr, fontsize=7); ax[1].set_xticks(range(len(key)))
ax[1].set_xticklabels([k.replace(' | ', '\n') for k in key], fontsize=8); ax[1].set_title('(b) CV RMSE by held-out district')
plt.colorbar(im, ax=ax[1], shrink=.7); plt.tight_layout(); plt.savefig('figures/m3_cv_stability.png', dpi=150); plt.close()

rows = []
for n, r in REG.items():
    s, f = score(y_te, P[n]), FOLD[n]
    rows.append({'Model': n, 'Family': r['family'], 'Features': len(r['feats']), 'Test R2': s['R2'], 'Test RMSE': s['RMSE'],
                 'MAE (log)': s['MAE_log'], 'MAE (mm)': s['MAE_mm'], 'CV RMSE': np.mean(f), 'CV SD': np.std(f, ddof=1),
                 'Worst fold': max(f), 'Worst district': dist_cv[n].idxmax(), 'Worst dist. RMSE': dist_cv[n].max()})
master = pd.DataFrame(rows).sort_values('Test RMSE').reset_index(drop=True)
master.round(4).to_csv('master_comparison.csv', index=False)
print(master.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(9, 6))
col = master['Family'].map({'ML': '#1B6F8E', 'Linear': '#C58A2B', 'Baseline': '#9AA5AB'})
ax.barh(master['Model'][::-1], master['Test RMSE'][::-1], color=col[::-1])
ax.set_xlabel('Test RMSE (log), lower is better'); ax.set_title('Master comparison, 2025 test set')
for f_, c in [('ML', '#1B6F8E'), ('Linear', '#C58A2B'), ('Baseline', '#9AA5AB')]: ax.barh([], [], color=c, label=f_)
ax.legend(); plt.tight_layout(); plt.savefig('figures/m3_master_comparison.png', dpi=150); plt.close()

lin_best = master[(master.Family == 'Linear') & master.Model.str.contains('forecast')].iloc[0]['Model']
show = [lin_best, 'RF | forecast', 'GB | forecast', 'KNN | forecast']
lo, hi = float(min(y_te.min(), min(P[m].min() for m in show))), float(max(y_te.max(), max(P[m].max() for m in show)))
fig, ax = plt.subplots(1, 4, figsize=(18, 4.6), sharex=True, sharey=True)
for a, m in zip(ax, show):
    hb = a.hexbin(y_te, P[m], gridsize=45, cmap='viridis', mincnt=1, bins='log'); a.plot([lo, hi], [lo, hi], 'r--', lw=1)
    a.set_title(f"{m}  (R²={r2_score(y_te, P[m]):.3f})", fontsize=10); a.set_xlabel('Actual log rainfall')
ax[0].set_ylabel('Predicted log rainfall'); plt.tight_layout(); plt.savefig('figures/m3_pred_vs_actual.png', dpi=150); plt.close()

B = 2000
ud, inv = np.unique(test['Date'].values, return_inverse=True); D = len(ud)
cnt = np.bincount(inv).astype(float)
rng = np.random.default_rng(SEED)
W = rng.multinomial(D, np.ones(D) / D, size=B).astype(float)            # B x D date counts
def boot_rmse(n):                                                         # RMSE of each resample
    sse = np.bincount(inv, weights=(y_te.values - P[n]) ** 2, minlength=D)
    return np.sqrt((W @ sse) / (W @ cnt))
BOOT = {n: boot_rmse(n) for n in REG}

def delta(a, b):                                                          # RMSE(a) - RMSE(b), with 95% interval
    d = BOOT[a] - BOOT[b]; return d.mean(), *np.percentile(d, [2.5, 97.5])

ref_lin = 'MLR-forecast | OLS'                                            # Member 2's headline model
fc_models = [n for n in master.Model if REG[n]['family'] != 'Baseline' and set(REG[n]['feats']) <= set(CANDIDATES)]
best_fc = master[master.Model.isin(fc_models)].iloc[0]['Model']
rows = []
for n in fc_models:
    d1, l1, h1 = delta(n, ref_lin); d2, l2, h2 = delta(n, best_fc)
    rows.append({'Model': n, 'RMSE': score(y_te, P[n])['RMSE'], 'vs MLR-forecast OLS': d1, 'CI low': l1, 'CI high': h1,
                 'Significantly better than MLR?': 'same model' if (h1 - l1 < 1e-3 and abs(d1) < 1e-3) else ('yes' if h1 < 0 else ('worse' if l1 > 0 else 'no')),
                 f'vs best ({best_fc})': d2, 'Tied with best?': 'yes' if (l2 <= 0 <= h2) else 'no', 'CI low ': l2, 'CI high ': h2})
boot_tbl = pd.DataFrame(rows); boot_tbl.round(4).to_csv('bootstrap_comparison.csv', index=False)
print('Deployable (past-information only) models, paired bootstrap over', D, 'test dates,', B, 'resamples'); print(boot_tbl.round(4).to_string(index=False))

HEAVY = 25.0
yh_tr, yh_te = (np.exp(y_tr) >= HEAVY).astype(int), (np.exp(y_te) >= HEAVY).astype(int)
print(f'Heavy days (>= {HEAVY:.0f} mm): train {yh_tr.mean():.1%}, test {yh_te.mean():.1%}')

def best_cut(y, s):                                                       # F1-maximising cut-off on training scores
    grid = np.unique(np.quantile(s, np.linspace(.5, .99, 100)))
    f1s = [f1_score(y, s >= c) for c in grid]; return grid[int(np.argmax(f1s))]

def clf_row(name, s_tr, s_te, log_scale=True):
    c = best_cut(yh_tr, s_tr); pred = s_te >= c
    return {'Model': name, 'Cut-off (mm / prob.)': np.exp(c) if log_scale else c, 'Precision': precision_score(yh_te, pred), 'Recall': recall_score(yh_te, pred),
            'F1': f1_score(yh_te, pred), 'ROC-AUC': roc_auc_score(yh_te, s_te), 'Avg precision': average_precision_score(yh_te, s_te)}

cls_rows, SCORES = [], {}
for n in [lin_best, 'RF | forecast', 'GB | forecast', 'KNN | forecast']:
    SCORES[n] = OOF[n], P[n]; cls_rows.append(clf_row(n + ' (alert if predicted rain >= cut-off, log scale)', *SCORES[n]))

fc = FEATSETS['forecast']
clf = RandomizedSearchCV(HistGradientBoostingClassifier(class_weight='balanced', random_state=SEED),
        {'learning_rate': loguniform(0.01, 0.2), 'max_depth': [2, 3, 4, 6], 'max_leaf_nodes': [8, 15, 31],
         'min_samples_leaf': [20, 50, 100], 'max_iter': [100, 200, 300]}, n_iter=10, cv=folds, scoring='roc_auc',
        random_state=SEED, n_jobs=-1).fit(train[fc], yh_tr)
oof_p = np.zeros(len(train))
for tr_i, va_i in folds:
    oof_p[va_i] = clone(clf.best_estimator_).fit(train[fc].iloc[tr_i], yh_tr.iloc[tr_i]).predict_proba(train[fc].iloc[va_i])[:, 1]
p_te = clf.best_estimator_.predict_proba(test[fc])[:, 1]; SCORES['Direct classifier (GB)'] = oof_p, p_te
cls_rows.append(clf_row('Direct classifier (GB), probability cut-off', oof_p, p_te, log_scale=False))
cls_tbl = pd.DataFrame(cls_rows); cls_tbl['Model'] = cls_tbl['Model'].str.replace(r' \(alert.*', '', regex=True)
cls_tbl.round(3).to_csv('heavy_rain_classification.csv', index=False); print(cls_tbl.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(5.8, 5))
for n, (_, s) in SCORES.items():
    fpr, tpr, _ = roc_curve(yh_te, s); ax.plot(fpr, tpr, label=f'{n[:28]} (AUC {roc_auc_score(yh_te, s):.3f})')
ax.plot([0, 1], [0, 1], 'k:', lw=1); ax.set_xlabel('False positive rate'); ax.set_ylabel('True positive rate')
ax.set_title(f'Heavy-rain (>= {HEAVY:.0f} mm) ROC, 2025'); ax.legend(fontsize=7); plt.tight_layout()
plt.savefig('figures/m3_heavy_rain_roc.png', dpi=150); plt.close()

tied = boot_tbl[boot_tbl['Tied with best?'] == 'yes'].Model.tolist()
FINAL = master[master.Model.isin(tied)].sort_values('CV RMSE').iloc[0]['Model']
print('Best test RMSE:', best_fc, '| statistically tied with it:', tied)
print('FINAL MODEL ->', FINAL)
print(master.loc[master.Model == FINAL, ['Model', 'Test R2', 'Test RMSE', 'MAE (log)', 'MAE (mm)', 'CV RMSE', 'CV SD', 'Worst fold']].round(3).to_string(index=False))
fm, FEATS = REG[FINAL]['est'], REG[FINAL]['feats']
pred_te = P[FINAL]; resid = y_te.values - pred_te
d_lin = delta(FINAL, ref_lin); print(f'RMSE change vs Member 2\'s MLR-forecast OLS: {d_lin[0]:+.4f}  95% CI [{d_lin[1]:+.4f}, {d_lin[2]:+.4f}]')

fit = pred_te; fig, ax = plt.subplots(2, 3, figsize=(16, 9))
ax[0, 0].hexbin(y_te, fit, gridsize=45, cmap='viridis', mincnt=1, bins='log'); ax[0, 0].plot([lo, hi], [lo, hi], 'r--', lw=1)
ax[0, 0].set_title(f'(a) Actual vs predicted: {FINAL}'); ax[0, 0].set_xlabel('Actual'); ax[0, 0].set_ylabel('Predicted')
ax[0, 1].hexbin(fit, resid, gridsize=45, cmap='viridis', mincnt=1, bins='log'); ax[0, 1].axhline(0, color='r')
ax[0, 1].set_title('(b) Residuals vs fitted'); ax[0, 1].set_xlabel('Fitted'); ax[0, 1].set_ylabel('Residual')
ax[0, 2].hist(resid, bins=60, density=True, alpha=.7); xs = np.linspace(resid.min(), resid.max(), 200)
ax[0, 2].plot(xs, np.exp(-.5 * ((xs - resid.mean()) / resid.std()) ** 2) / (resid.std() * np.sqrt(2 * np.pi)), 'r'); ax[0, 2].set_title('(c) Residual distribution (red = normal)')
mon = test['Month'].values; ax[1, 0].boxplot([resid[mon == k] for k in range(1, 13)], flierprops=dict(markersize=2)); ax[1, 0].set_xticklabels(range(1, 13))
ax[1, 0].axhline(0, color='r'); ax[1, 0].set_title('(d) Residuals by month'); ax[1, 0].set_xlabel('Month')
rd = pd.Series(resid, index=test['District'].values); order = rd.groupby(level=0).median().sort_values().index
ax[1, 1].boxplot([rd[d].values for d in order], vert=False, flierprops=dict(markersize=2)); ax[1, 1].set_yticklabels(order); ax[1, 1].axvline(0, color='r')
ax[1, 1].tick_params(axis='y', labelsize=6); ax[1, 1].set_title('(e) Residuals by district')
ts = pd.Series(resid, index=test['Date'].values).groupby(level=0).mean(); ax[1, 2].plot(ts.index, ts.rolling(7, min_periods=1).mean()); ax[1, 2].axhline(0, color='r')
ax[1, 2].set_title('(f) 7-day mean residual over 2025'); ax[1, 2].tick_params(axis='x', rotation=30)
plt.tight_layout(); plt.savefig('figures/m3_residuals_final.png', dpi=150); plt.close()
print(f'Residual mean {resid.mean():+.3f}, SD {resid.std():.3f}; lag-1 autocorrelation of daily mean residual {ts.autocorr():.2f}')

pi = permutation_importance(fm, test[FEATS], y_te, scoring='neg_root_mean_squared_error', n_repeats=20, random_state=SEED, n_jobs=-1)
imp = pd.DataFrame({'Feature': FEATS, 'Importance': pi.importances_mean, 'SD': pi.importances_std}).sort_values('Importance', ascending=False)
imp.round(4).to_csv('permutation_importance.csv', index=False); print(imp.round(4).to_string(index=False))
top = imp.Feature.head(4).tolist()
plt.figure(figsize=(7, 4)); plt.barh(imp.Feature[::-1], imp.Importance[::-1], xerr=imp.SD[::-1], color='#1B6F8E')
plt.xlabel('Increase in test RMSE when the feature is shuffled'); plt.title(f'Permutation importance, {FINAL}')
plt.tight_layout(); plt.savefig('figures/m3_permutation_importance.png', dpi=150); plt.close()
fig, ax = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
PartialDependenceDisplay.from_estimator(fm, train[FEATS], top, ax=ax, kind='average'); ax[0].set_ylabel('Predicted log rainfall')
plt.suptitle(f'Partial dependence, {FINAL}', y=1.02); plt.tight_layout(); plt.savefig('figures/m3_partial_dependence.png', dpi=150, bbox_inches='tight'); plt.close()

oof_res = y_tr.values - OOF[FINAL]; q_lo, q_hi = np.percentile(oof_res, [10, 90])
lo_mm, hi_mm = np.exp(pred_te + q_lo), np.exp(pred_te + q_hi); act = np.exp(y_te.values); pmm = np.exp(pred_te)
print(f'80% range = prediction x [{np.exp(q_lo):.2f}, {np.exp(q_hi):.2f}]  | test coverage {np.mean((act >= lo_mm) & (act <= hi_mm)):.1%}  | median width {np.median(hi_mm - lo_mm):.1f} mm')

cls = pd.cut(act, [0, 5, 25, 64.5, np.inf], labels=['Light (<5)', 'Moderate (5-25)', 'Heavy (25-64.5)', 'Very heavy (>=64.5)'], right=False)
by = pd.DataFrame({'cls': cls, 'abs': abs(act - pmm), 'bias': pmm - act}).groupby('cls').agg(Days=('abs', 'size'), MAE_mm=('abs', 'mean'), Mean_bias_mm=('bias', 'mean'))
print(); print(by.round(1).to_string())
reg_ = pd.DataFrame({'Region': np.where(test['Coastal'] == 1, 'Coastal', 'Inland'), 'abs': abs(act - pmm), 'log_abs': abs(resid)}).groupby('Region').mean().round(3)
print(); print(reg_.rename(columns={'abs': 'MAE_mm', 'log_abs': 'MAE_log'}).to_string())
print(f'\nMedian absolute error {np.median(abs(act - pmm)):.1f} mm vs mean {np.mean(abs(act - pmm)):.1f} mm (the mean is pulled up by a few very wet days)')
by.round(2).to_csv('error_by_intensity.csv')

tr = train.assign(Lag1_mm=np.exp(train['Lag1']))
dm = tr.groupby('District')[['Dist_Median', 'Coastal', 'Mean7', 'Count7', 'Stations_Lag1', 'Lag1']].median()
dmm = tr.groupby(['District', 'Month'])[['Mean7', 'Count7', 'Stations_Lag1', 'Lag1']].median()         .rename(columns={'Mean7': 'mean7', 'Count7': 'count7', 'Stations_Lag1': 'stations', 'Lag1': 'lag1'})
c_alert = best_cut(yh_tr, OOF[FINAL]); a_pred = pred_te >= c_alert
meta = {'alert_mm': float(np.exp(c_alert)), 'alert_precision': float(precision_score(yh_te, a_pred)), 'alert_recall': float(recall_score(yh_te, a_pred)),
        'final_model': FINAL, 'features': FEATS, 'range_log': [float(q_lo), float(q_hi)], 'coverage_test': float(np.mean((act >= lo_mm) & (act <= hi_mm))),
        'heavy_mm': HEAVY, 'test': {k: float(v) for k, v in score(y_te, pred_te).items()},
        'districts': {d: {'dist_median': float(r.Dist_Median), 'coastal': int(r.Coastal), 'mean7': float(r.Mean7), 'count7': float(r.Count7),
                          'stations': float(r.Stations_Lag1), 'lag1': float(r.Lag1),
                          'months': {int(m): {k: float(v) for k, v in dmm.loc[(d, m)].items()} for m in dmm.loc[d].index}} for d, r in dm.iterrows()}}
import sklearn; meta['sklearn'] = sklearn.__version__
joblib.dump(fm, 'rain_model.joblib'); json.dump(meta, open('app_meta.json', 'w'), indent=1)
print('Saved rain_model.joblib and app_meta.json |', len(meta['districts']), 'districts | features:', FEATS)

APP = r'''
import json, math, joblib
import numpy as np, pandas as pd
import streamlit as st

MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']

@st.cache_resource
def load():
    return joblib.load('rain_model.joblib'), json.load(open('app_meta.json'))

def make_row(meta, district, month, prev_mm, mean7_mm=None, count7=None, stations=None):
    d = meta['districts'][district]; m = d['months'].get(str(month), d)          # district-month typicals, district fallback
    lag1 = math.log(max(prev_mm, 0.1))
    mean7 = math.log(mean7_mm) if mean7_mm else m['mean7'] + (lag1 - m['lag1']) / 7   # yesterday is 1 of the 7 days
    row = {'Lag1': lag1, 'Mean7': mean7, 'Count7': count7 if count7 is not None else m['count7'],
           'Stations_Lag1': stations if stations is not None else m['stations'], 'Coastal': d['coastal'],
           'Month_sin': math.sin(2 * math.pi * month / 12), 'Month_cos': math.cos(2 * math.pi * month / 12), 'Dist_Median': d['dist_median']}
    return pd.DataFrame([row])[meta['features']]

def predict(model, meta, X):
    p = float(model.predict(X)[0]); lo, hi = meta['range_log']
    return math.exp(p), math.exp(p + lo), math.exp(p + hi)

def main():
    st.set_page_config(page_title='Karnataka rainfall estimator', layout='centered')
    model, meta = load()
    st.title('Karnataka rainfall estimator')
    st.caption(f"Model: {meta['final_model']} | trained on 2021-2024, tested on 2025 (R\u00b2 {meta['test']['R2']:.2f} on the log scale). "
               'Estimates the district-average rainfall on a day that follows a rainy day.')
    c1, c2 = st.columns(2)
    district = c1.selectbox('District', sorted(meta['districts']), index=sorted(meta['districts']).index('Udupi') if 'Udupi' in meta['districts'] else 0)
    month = c2.selectbox('Month', range(1, 13), format_func=lambda m: MONTHS[m - 1], index=6)
    prev = st.slider('Rainfall yesterday (mm)', 0.5, 150.0, 10.0, 0.5)
    with st.expander('Advanced inputs (defaults are typical for the district and month)'):
        use = st.checkbox('Override the defaults')
        m7 = st.number_input('Average rainfall over the last 7 rainy-day records (mm)', 0.1, 300.0, 5.0) if use else None
        cnt = st.slider('Rainy days among the last 7', 0, 7, 4) if use else None
        stn = st.number_input('Stations that reported yesterday', 1, 60, 5) if use else None
    mm, lo, hi = predict(model, meta, make_row(meta, district, month, prev, m7, cnt, stn))
    st.metric('Predicted rainfall today', f'{mm:.1f} mm')
    st.write(f'Likely range (80%): **{lo:.1f} to {hi:.1f} mm**. On the 2025 test data this range held on {meta["coverage_test"]:.0%} of days.')
    heavy, alert = meta['heavy_mm'], meta['alert_mm']
    if mm >= alert:
        st.warning(f"Heavy-rain watch: the estimate is at or above {alert:.0f} mm. Heavy days (>= {heavy:.0f} mm) are often under-predicted, so treat this as a prompt to check, not a forecast.")
    else:
        st.success(f"Below the heavy-rain watch level ({alert:.0f} mm). The watch caught about {meta['alert_recall']:.0%} of heavy days in 2025, and {meta['alert_precision']:.0%} of its alerts were right.")
    xs = np.unique(np.round(np.geomspace(0.5, 150, 40), 2))
    curve = pd.DataFrame({'Rainfall yesterday (mm)': xs, 'Predicted today (mm)': [predict(model, meta, make_row(meta, district, month, x, m7, cnt, stn))[0] for x in xs]})
    st.subheader(f'{district}, {MONTHS[month - 1]}: prediction against yesterday\'s rainfall')
    st.line_chart(curve, x='Rainfall yesterday (mm)', y='Predicted today (mm)')
    st.caption('Indicative only: the model is built on days that follow a rainy day, and heavy-rain days tend to be under-predicted.')

if __name__ == '__main__':
    main()
'''
open('app.py', 'w').write(APP.lstrip())
print('Wrote app.py. Run locally with:  pip install streamlit joblib scikit-learn pandas  then  streamlit run app.py')

# sanity check of the demo logic without launching Streamlit (loads the saved model exactly like app.py does)
import importlib.util, sys
spec = importlib.util.spec_from_file_location('app', 'app.py'); app = importlib.util.module_from_spec(spec)
try: spec.loader.exec_module(app)
except Exception as e: print('Streamlit not installed here (fine in Colab for this check):', e); app = None
if app:
    mdl, mt = joblib.load('rain_model.joblib'), json.load(open('app_meta.json'))
    for d, m_, p_ in [('Udupi', 7, 40), ('Udupi', 7, 2), ('Kolar', 12, 5), ('Bagalkote', 10, 20)]:
        mm_, lo_, hi_ = app.predict(mdl, mt, app.make_row(mt, d, m_, p_))
        print(f"{d:<10} month {m_:>2}, yesterday {p_:>3} mm -> predicted {mm_:.1f} mm (80% range {lo_:.1f} to {hi_:.1f})")

OUT = ['predictions_test_all.csv', 'master_comparison.csv', 'cv_by_fold.csv', 'cv_by_district.csv', 'bootstrap_comparison.csv',
       'heavy_rain_classification.csv', 'permutation_importance.csv', 'tuning_results.csv', 'error_by_intensity.csv',
       'rain_model.joblib', 'app_meta.json', 'app.py'] + sorted(glob.glob('figures/m3_*.png'))
import zipfile
with zipfile.ZipFile('member3_outputs.zip', 'w') as z:
    for f in OUT: z.write(f)
try:
    from google.colab import files
    files.download('member3_outputs.zip')
except ImportError:
    print('Not on Colab. Everything is zipped in member3_outputs.zip:', *OUT, sep='\n  ')


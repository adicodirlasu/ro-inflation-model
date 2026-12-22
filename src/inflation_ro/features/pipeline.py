"""Pipeline de feature engineering strict in-window (zero leakage) pentru inflatia din Romania."""

from __future__ import annotations

from datetime import date
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.filters.hp_filter import hpfilter


def orthodox_easter_date(year: int) -> date:
    """Calculeaza data Pastelui Ortodox in calendarul Gregorian (algoritmul Meeus)."""
    a = year % 4
    b = year % 7
    c = year % 19
    d = (19 * c + 15) % 30
    e = (2 * a + 4 * b - d + 34) % 7
    month = (d + e + 114) // 31
    day = ((d + e + 114) % 31) + 1
    # Conversie calendar Iulian -> Gregorian (+13 zile pentru secolele XX-XXI)
    julian_ts = pd.Timestamp(year=year, month=month, day=day)
    greg_ts = julian_ts + pd.Timedelta(days=13)
    return greg_ts.date()


def orthodox_easter_month_indicator(index: pd.PeriodIndex) -> pd.Series:
    """Returneaza 1.0 in luna in care cade Pastele Ortodox (0.0 in rest)."""
    easter_periods = {
        pd.Period(f"{d.year}-{d.month:02d}", freq="M")
        for d in (orthodox_easter_date(y) for y in sorted(set(index.year)))
    }
    vals = [1.0 if p in easter_periods else 0.0 for p in index]
    return pd.Series(vals, index=index, name="orthodox_easter")


def one_sided_hp_cycle(series: pd.Series, lamb: float = 14400.0, min_obs: int = 24) -> pd.Series:
    """
    Filtru Hodrick-Prescott strict unilateral (one-sided): la fiecare moment t,
    estimeaza trendul folosind exclusiv [0..t] pentru a elimina scurgerea de informatie viitoare.
    """
    s = series.astype(float)
    out = pd.Series(np.nan, index=s.index, name=f"{s.name or 'series'}_hp1s_gap")
    valid_pos = np.where(s.notna())[0]
    if len(valid_pos) < min_obs:
        return out

    # Pastram doar subseria fara NaN interne/de inceput prin ffill local pe observatiile deja publicate
    for i in range(min_obs - 1, len(s)):
        sub = s.iloc[: i + 1].dropna()
        if len(sub) < min_obs or pd.isna(s.iloc[i]):
            continue
        cycle, _trend = hpfilter(sub.to_numpy(dtype=float), lamb=lamb)
        out.iloc[i] = float(cycle[-1])
    return out


class _InWindowBlockPCA:
    """Extractor SVD/PCA determinist fit-uit exclusiv pe fereastra de training."""

    def __init__(self, columns: List[str], n_components: int, prefix: str):
        self.columns = columns
        self.n_components = n_components
        self.prefix = prefix
        self.medians_: Optional[pd.Series] = None
        self.means_: Optional[np.ndarray] = None
        self.stds_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None
        self.active_cols_: List[str] = []

    def fit(self, df: pd.DataFrame) -> "_InWindowBlockPCA":
        avail = [c for c in self.columns if c in df.columns and df[c].notna().sum() >= 12]
        self.active_cols_ = avail
        if not avail:
            return self
        sub = df[avail].astype(float)
        self.medians_ = sub.median().fillna(0.0)
        filled = sub.fillna(self.medians_)
        mat = filled.to_numpy(dtype=float)
        self.means_ = mat.mean(axis=0)
        self.stds_ = np.where(mat.std(axis=0) > 1e-8, mat.std(axis=0), 1.0)
        z = (mat - self.means_) / self.stds_
        _u, _s, vt = np.linalg.svd(z, full_matrices=False)
        k = min(self.n_components, vt.shape[0])
        self.components_ = vt[:k].T
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.active_cols_ or self.components_ is None or self.medians_ is None:
            return pd.DataFrame(index=df.index)
        sub = df[self.active_cols_].astype(float).fillna(self.medians_)
        mat = sub.to_numpy(dtype=float)
        z = (mat - self.means_) / self.stds_
        proj = z @ self.components_
        cols = [f"{self.prefix}_PC{i+1}" for i in range(proj.shape[1])]
        return pd.DataFrame(proj, index=df.index, columns=cols)


class InflationFeaturePipeline:
    """
    Construieste matricea de caracteristici strict in-window:
    de-sezonare, laguri parcimonioase, momentum 3M/3M, transformari economice si Block-PCA.
    """

    def __init__(
        self,
        real_cols: Optional[List[str]] = None,
        monetary_cols: Optional[List[str]] = None,
        survey_prefix: str = "EI_",
    ):
        self.real_cols = real_cols or [
            "RO_IPI_INDEX",
            "RO_RETAIL_INDEX",
            "RO_SERVICES_POP_INDEX",
            "RO_CONSTRUCTION_INDEX",
            "RO_UNEMPLOYMENT_SA",
        ]
        self.monetary_cols = monetary_cols or [
            "RO_POLICY",
            "ROBOR_3M",
            "EURRON",
            "USDRON",
            "RO_YIELD_SLOPE_10Y_1Y",
        ]
        self.survey_prefix = survey_prefix
        self.seasonal_effects_: Optional[np.ndarray] = None
        self.block_pcas_: List[_InWindowBlockPCA] = []
        self.target_col_: str = ""

    def _build_base_macro_transforms(self, df: pd.DataFrame, target_mom: pd.Series) -> pd.DataFrame:
        feats: Dict[str, pd.Series] = {}
        # De-sezonare folosind efectele lunare + Paste estimate STRICT pe train
        easter = orthodox_easter_month_indicator(df.index)
        if self.seasonal_effects_ is not None:
            month_idx = df.index.month.to_numpy() - 1
            seas = pd.Series(self.seasonal_effects_[month_idx], index=df.index)
            target_sa = target_mom - seas
        else:
            target_sa = target_mom.copy()
        feats["target_mom_sa"] = target_sa
        feats["orthodox_easter"] = easter

        for lag in (1, 2, 3, 6, 12):
            feats[f"target_sa_lag{lag}"] = target_sa.shift(lag)

        # Inflation Momentum 3M/3M anualizat din variatia ajustata sezonier
        roll3 = target_sa.rolling(3, min_periods=3).mean()
        feats["inflation_momentum_3m_ann"] = (roll3 - roll3.shift(3)) * 4.0

        # Transformari log-diferenta lunare pentru determinanti macro in nivel/indice
        log_diff_cols = [
            "EURRON",
            "USDRON",
            "RO_NET_WAGE",
            "BRENT",
            "TTF",
            "MATIF_GRAU",
            "EEX_BASE_M1",
        ]
        for col in log_diff_cols:
            if col in df.columns:
                s = pd.to_numeric(df[col], errors="coerce")
                dlog = 100.0 * np.log(s / s.shift(1))
                feats[f"dlog_{col}_lag1"] = dlog.shift(1)
                feats[f"dlog_{col}_lag3"] = dlog.shift(3)

        # RO_PPI este exprimat in rata anuala YoY (%) -> fara log, doar nivel/diferenta + pipeline pressure
        if "RO_PPI" in df.columns:
            ppi_s = pd.to_numeric(df["RO_PPI"], errors="coerce")
            feats["RO_PPI_lag1"] = ppi_s.shift(1)
            feats["d_RO_PPI_lag1"] = ppi_s.diff().shift(1)
            feats["pipeline_pressure_lag1"] = (ppi_s / 12.0).shift(1) - target_mom.shift(1)

        # Interactiune non-liniara ERPT x regim de inflatie inalta (>4% YoY)
        if "EURRON" in df.columns and "RO_CPI_YOY" in df.columns:
            eur = pd.to_numeric(df["EURRON"], errors="coerce")
            d_eur = 100.0 * np.log(eur / eur.shift(1))
            high_reg = (pd.to_numeric(df["RO_CPI_YOY"], errors="coerce").shift(1) > 4.0).astype(float)
            feats["erpt_x_high_reg_lag1"] = d_eur.shift(1) * high_reg

        # Activity gap strict unilateral pe IPI (sau Retail)
        if "RO_IPI_INDEX" in df.columns:
            ipi_log = np.log(pd.to_numeric(df["RO_IPI_INDEX"], errors="coerce").clip(lower=1e-6)) * 100.0
            feats["ipi_hp1s_gap_lag2"] = one_sided_hp_cycle(ipi_log, lamb=14400.0, min_obs=24).shift(2)

        # Indicatori cross-sectional si anticipatii CFA
        for direct_col in [
            "IPC_TRIMMED_MEAN_15_MOM",
            "IPC_MEDIAN_MOM",
            "IPC_DIFFUSION_GT3",
            "IPC_DIFFUSION_GT5",
            "CFA_INFLATION_12M",
        ]:
            if direct_col in df.columns:
                feats[f"{direct_col}_lag1"] = pd.to_numeric(df[direct_col], errors="coerce").shift(1)

        return pd.DataFrame(feats, index=df.index)

    def fit(self, train_df: pd.DataFrame, target_mom: pd.Series) -> "InflationFeaturePipeline":
        """Estimeaza efectele sezoniere si factorii Block-PCA exclusiv pe train_df."""
        y = target_mom.reindex(train_df.index).dropna()
        if len(y) >= 24:
            # Medii lunare centrate strict in-window
            month_means = y.groupby(y.index.month).mean()
            overall = y.mean()
            effects = np.zeros(12, dtype=float)
            for m in range(1, 13):
                if m in month_means.index:
                    effects[m - 1] = float(month_means.loc[m] - overall)
            self.seasonal_effects_ = effects
        else:
            self.seasonal_effects_ = np.zeros(12, dtype=float)

        base_df = self._build_base_macro_transforms(train_df, target_mom.reindex(train_df.index))
        survey_cols = [c for c in train_df.columns if str(c).startswith(self.survey_prefix)]

        # Cream trasformarile de lag1 pentru blocurile PCA
        pca_inputs = train_df.shift(1)
        self.block_pcas_ = [
            _InWindowBlockPCA(self.real_cols, n_components=2, prefix="REAL").fit(pca_inputs),
            _InWindowBlockPCA(self.monetary_cols, n_components=1, prefix="MON").fit(pca_inputs),
            _InWindowBlockPCA(survey_cols, n_components=1, prefix="SURV").fit(pca_inputs),
        ]
        _ = base_df  # validare constructie
        return self

    def transform(self, df: pd.DataFrame, target_mom: pd.Series) -> pd.DataFrame:
        """Transforma DataFrame-ul folosind exclusiv parametrii estimati in fit()."""
        base_df = self._build_base_macro_transforms(df, target_mom.reindex(df.index))
        pca_inputs = df.shift(1)
        pca_frames = [pca.transform(pca_inputs) for pca in self.block_pcas_]
        out = pd.concat([base_df] + pca_frames, axis=1)
        return out

// rpart's node evaluation and split search for the "anova" and "class" methods and a continuous predictor: anova.c and
// gini.c of rpart (Therneau, Atkinson and Ripley; GPL-2 | GPL-3), expression for expression, without the branches for
// categorical predictors. No include guard: rpart_own.cpp includes this file twice, once with a*b + c rounded in two
// steps and once with clang allowed to fuse it within an expression, because the installed rpart may have been compiled
// either way and a refit has to give that rpart's numbers (see rpart_own.cpp). The observation weights stay in the
// expressions (they are all 1 here) so that the same operations are fused as in rpart's own code.

static inline double gini_impure1(double p) { return p * (1.0 - p); }
static inline double gini_impure2(double p) { if (p == 0) return 0.0; else return -p * std::log(p); }

// anovass(): the mean and the sum of squares of a node
static void anova_eval(int n, const double* y, double* value, double* risk, const double* wt) {
  int i;
  double temp = 0., twt = 0.;
  double mean, ss;
  for (i = 0; i < n; i++) {
    temp += y[i] * wt[i];
    twt += wt[i];
  }
  mean = temp / twt;
  ss = 0;
  for (i = 0; i < n; i++) {
    temp = y[i] - mean;
    ss += temp * temp * wt[i];
  }
  *value = mean;
  *risk = ss;
}

// anova(): the best split point of a continuous predictor (x sorted, y and wt in the same order)
static void anova_choose(int n, const double* y, const double* x, int edge, double* improve, double* split, int* csplit,
                         double myrisk, const double* wt) {
  int i;
  double temp;
  double left_sum, right_sum;
  double left_wt, right_wt;
  int left_n, right_n;
  double grandmean, best;
  int direction = -1;
  int where = 0;
  right_wt = 0;
  right_n = n;
  right_sum = 0;
  for (i = 0; i < n; i++) {
    right_sum += y[i] * wt[i];
    right_wt += wt[i];
  }
  grandmean = right_sum / right_wt;
  left_sum = 0;
  left_wt = 0;
  left_n = 0;
  right_sum = 0;
  best = 0;
  for (i = 0; right_n > edge; i++) {
    left_wt += wt[i];
    right_wt -= wt[i];
    left_n++;
    right_n--;
    temp = (y[i] - grandmean) * wt[i];
    left_sum += temp;
    right_sum -= temp;
    if (x[i + 1] != x[i] && left_n >= edge) {
      temp = left_sum * left_sum / left_wt + right_sum * right_sum / right_wt;
      if (temp > best) {
        best = temp;
        where = i;
        if (left_sum < right_sum)
          direction = -1;
        else
          direction = 1;
      }
    }
  }
  *improve = best / myrisk;
  if (best > 0) {
    csplit[0] = direction;
    *split = (x[where] + x[where + 1]) / 2;
  }
}

// giniinit(): the class frequencies, the priors and the altered priors. y holds the class codes 1, 2, ... as doubles.
static void gini_init(int n, const double* y, const double* parm, Gini* g, const double* wt) {
  int i, j, k;
  double temp;
  int numclass = 0;
  for (i = 0; i < n; i++)
    if (y[i] > numclass)
      numclass = (int) y[i];
  g->numclass = numclass;
  g->entropy = parm[numclass + numclass * numclass] == 2;
  double* prior = g->prior; double* aprior = g->aprior; double* freq = g->freq; double* loss = g->loss;
  for (i = 0; i < numclass; i++)
    freq[i] = 0;
  temp = 0;
  for (i = 0; i < n; i++) {
    j = (int) y[i] - 1;
    freq[j] += wt[i];
    temp += wt[i];
  }
  for (i = 0; i < numclass; i++)
    freq[i] /= temp;
  temp = 0;
  for (i = 0; i < numclass; i++) {
    prior[i] = parm[i];
    aprior[i] = 0;
    for (j = 0; j < numclass; j++) {
      k = numclass * j + i;
      loss[k] = parm[numclass + k];
      temp += loss[k] * prior[i];
      aprior[i] += loss[k] * prior[i];
    }
  }
  for (i = 0; i < numclass; i++) {
    if (freq[i] > 0) {
      prior[i] /= freq[i];
      aprior[i] /= (temp * freq[i]);
    }
  }
}

// ginidev(): the class counts of a node (value[1], value[2], ...) and its misclassification risk
static void gini_eval(int n, const double* y, double* value, double* risk, const double* wt, Gini* g) {
  int i, j, max = 0;
  double temp, dev = 0;
  double prob;
  const int numclass = g->numclass;
  double* freq = g->freq; const double* prior = g->prior; const double* loss = g->loss;
  for (i = 0; i < numclass; i++)
    freq[i] = 0;
  temp = 0;
  for (i = 0; i < n; i++) {
    j = (int) y[i] - 1;
    freq[j] += wt[i];
    temp += wt[i] * prior[j];
  }
  prob = temp;
  for (i = 0; i < numclass; i++) {
    temp = 0;
    for (j = 0; j < numclass; j++)
      temp += freq[j] * loss[i * numclass + j] * prior[j];
    if (i == 0 || temp < dev) {
      max = i;
      dev = temp;
    }
  }
  value[0] = max + 1;
  for (i = 0; i < numclass; i++)
    value[i + 1] = freq[i];
  value[numclass + 1] = prob;
  *risk = dev;
}

// gini(): the best split point of a continuous predictor (x sorted, y and wt in the same order)
static void gini_choose(int n, const double* y, const double* x, int edge, double* improve, double* split, int* csplit,
                        const double* wt, const Gini* g) {
  int i, j;
  double lwt, rwt;
  int rtot, ltot;
  int direction = -1, where = 0;
  double total_ss, best, temp, p;
  double lmean, rmean;
  const int numclass = g->numclass;
  const double* aprior = g->aprior;
  const bool entropy = g->entropy;
  double left[RPT_MAX_CLASS], right[RPT_MAX_CLASS];
  for (i = 0; i < numclass; i++) {
    left[i] = 0;
    right[i] = 0;
  }
  lwt = 0;
  rwt = 0;
  rtot = 0;
  ltot = 0;
  for (i = 0; i < n; i++) {
    j = (int) y[i] - 1;
    rwt += aprior[j] * wt[i];
    right[j] += wt[i];
    rtot++;
  }
  total_ss = 0;
  for (i = 0; i < numclass; i++) {
    temp = aprior[i] * right[i] / rwt;
    total_ss += rwt * (entropy ? gini_impure2(temp) : gini_impure1(temp));
  }
  best = total_ss;
  for (i = 0; rtot > edge; i++) {
    j = (int) y[i] - 1;
    rwt -= aprior[j] * wt[i];
    lwt += aprior[j] * wt[i];
    rtot--;
    ltot++;
    right[j] -= wt[i];
    left[j] += wt[i];
    if (ltot >= edge && x[i + 1] != x[i]) {
      temp = 0;
      lmean = 0;
      rmean = 0;
      for (j = 0; j < numclass; j++) {
        p = aprior[j] * left[j] / lwt;
        temp += lwt * (entropy ? gini_impure2(p) : gini_impure1(p));
        lmean += p * j;
        p = aprior[j] * right[j] / rwt;
        temp += rwt * (entropy ? gini_impure2(p) : gini_impure1(p));
        rmean += p * j;
      }
      if (temp < best) {
        best = temp;
        where = i;
        direction = lmean < rmean ? -1 : 1;
      }
    }
  }
  *improve = total_ss - best;
  if (*improve > 0) {
    csplit[0] = direction;
    *split = (x[where] + x[where + 1]) / 2;
  }
}

// ---- gini() for two classes with unit weights and altered priors of exactly 1 (the priors are the class shares) ----
// rpart's loop keeps the class weights on each side as doubles in memory, adding one at each observation, and
// evaluates its criterion, with four divisions, at every point where x changes; each observation waits on the store
// of the one before. With unit weights and altered priors of exactly 1 every one of those numbers is a count: the
// counts are kept as integers here, and each point first gets the criterion without a division, as the fraction
//   (l0 l1 rwt + r0 r1 lwt) / (lwt rwt),
// half of rpart's sum over classes and sides of weight * p * (1 - p), exactly, in real arithmetic. Fractions are
// compared by cross-multiplication. rpart's computed value and this one differ by rounding only, by less than `slack`
// below, so a point further than that from the smallest fraction cannot hold rpart's smallest value. The points
// within it are kept, and rpart's own expression is evaluated at those few, in order, with rpart's rule (the first
// strictly smaller value wins): the split point, its direction and its improvement are rpart's. If more points are
// kept than the list holds, rpart's loop is run instead. counts: the node's two class counts (gini_eval's value[1]
// and value[2]), which are the same for every predictor.

#define RPT_KEEP 24

static void gini_choose_fast(int n, const double* y, const double* x, int edge, double* improve, double* split, int* csplit,
                             const double* wt, const Gini* g, const double* counts) {
  const double* aprior = g->aprior;
  if (g->numclass != 2 || g->entropy || aprior[0] != 1.0 || aprior[1] != 1.0 || n > 100000) {
    gini_choose(n, y, x, edge, improve, split, csplit, wt, g);
    return;
  }
  int i, j;
  double lwt, rwt;
  int direction = -1, where = 0;
  double total_ss, best, temp, p;
  double lmean, rmean;
  const int numclass = 2;
  double left[RPT_MAX_CLASS], right[RPT_MAX_CLASS];
  right[0] = counts[0];
  right[1] = counts[1];
  rwt = (double) n;
  total_ss = 0;
  for (i = 0; i < numclass; i++) {
    temp = aprior[i] * right[i] / rwt;
    total_ss += rwt * gini_impure1(temp);
  }
  best = total_ss;
  struct Kept { int i, ltot, l1; double num, den; };
  Kept kept[RPT_KEEP]; int nkept = 0; bool full = false;
  double num_best = 0, den_best = 0, slack_best = 0; bool have = false;
  const double slack = 48.0 * (double) n * (double) n * 2.220446049250313e-16;
  const int n1 = (int) counts[1];
  int ltot = 0, rtot = n, l1 = 0;
  for (i = 0; rtot > edge; i++) {
    l1 += (int) y[i] - 1;
    rtot--;
    ltot++;
    if (ltot >= edge && x[i + 1] != x[i]) {
      // the fraction's numerator and denominator are whole numbers (below 2^53 for n <= 100000): exact in 64-bit integers
      const long long r1 = n1 - l1, r0 = rtot - r1, l0 = ltot - l1;
      const double num = (double) (l0 * (long long) l1 * rtot + r0 * r1 * ltot), den = (double) ((long long) ltot * rtot);
      bool keep;
      if (!have) { have = true; num_best = num; den_best = den; slack_best = slack * den_best; keep = true; }
      else {
        const double mine = num * den_best, theirs = num_best * den;
        if (mine < theirs) {
          num_best = num; den_best = den; slack_best = slack * den_best; keep = true;
          int m = 0;
          for (int q = 0; q < nkept; q++) if (kept[q].num * den_best <= num_best * kept[q].den + slack_best * kept[q].den) kept[m++] = kept[q];
          nkept = m;
        } else keep = mine <= theirs + slack_best * den;
      }
      if (keep) {
        if (nkept == RPT_KEEP) { full = true; break; }
        Kept& e = kept[nkept++]; e.i = i; e.ltot = ltot; e.l1 = l1; e.num = num; e.den = den;
      }
    }
  }
  if (full) { gini_choose(n, y, x, edge, improve, split, csplit, wt, g); return; }
  for (int q = 0; q < nkept; q++) {
    left[1] = (double) kept[q].l1; left[0] = (double) (kept[q].ltot - kept[q].l1);
    right[1] = (double) (n1 - kept[q].l1); right[0] = (double) ((n - kept[q].ltot) - (n1 - kept[q].l1));
    lwt = (double) kept[q].ltot; rwt = (double) (n - kept[q].ltot);
    temp = 0;
    lmean = 0;
    rmean = 0;
    for (j = 0; j < numclass; j++) {
      p = aprior[j] * left[j] / lwt;
      temp += lwt * gini_impure1(p);
      lmean += p * j;
      p = aprior[j] * right[j] / rwt;
      temp += rwt * gini_impure1(p);
      rmean += p * j;
    }
    if (temp < best) {
      best = temp;
      where = kept[q].i;
      direction = lmean < rmean ? -1 : 1;
    }
  }
  *improve = total_ss - best;
  if (*improve > 0) {
    csplit[0] = direction;
    *split = (x[where] + x[where + 1]) / 2;
  }
}
#undef RPT_KEEP

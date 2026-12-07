# ---------------------------------------------------------
# [Lec 06] 다중회귀 행렬 추정 (최소제곱추정량 및 분산)
# ---------------------------------------------------------
# 가상 데이터 셋업 (반드시 n > p 이어야 함)
Y <- c(15, 25, 30, 28, 40)
X1 <- c(10, 20, 20, 30, 40)
X2 <- c(5, 10, 15, 10, 20)

n <- length(Y)
p <- 3 # 베타0, 베타1, 베타2

# 1. 디자인 행렬 구성 (절편을 위한 1벡터 추가 필수!)
X <- cbind(1, X1, X2) 
Y_mat <- matrix(Y, ncol=1)

# 2. 회귀계수 베타햇(betahat) 행렬 연산: (X'X)^-1 X'Y
XTX_inv <- solve(t(X) %*% X)
betahat <- XTX_inv %*% t(X) %*% Y_mat

# 3. 투영행렬(Hat Matrix)과 적합값, 잔차
H <- X %*% XTX_inv %*% t(X)
Yhat <- H %*% Y_mat
e <- Y_mat - Yhat

# 4. 잔차의 분산(MSE)과 회귀계수의 분산-공분산 행렬
MSE <- sum(e^2) / (n - p)
Cov_betahat <- MSE * XTX_inv # 이 행렬의 대각원소에 루트를 씌우면 표준오차(se)가 됨

# ---------------------------------------------------------
# [Lec 07] 축소모형 vs 완전모형 비교 (일반선형검정, GLT)
# ---------------------------------------------------------
fit_F <- lm(Y ~ X1 + X2) # 완전모형 (Full Model)
fit_R <- lm(Y ~ X1)      # 축소모형 (Reduced Model)

# 방법 1: R 내장 함수 활용 (간단한 방법)
anova(fit_R, fit_F) 

# 방법 2: 수리적 직접 계산 (시험 서술용)
SSE_F <- sum(resid(fit_F)^2)
SSE_R <- sum(resid(fit_R)^2)
df_F <- fit_F$df.residual
df_R <- fit_R$df.residual

# F 검정통계량: (SSE의 감소량 / 추가된 파라미터 수) / (완전모형의 MSE)
F_star <- ((SSE_R - SSE_F) / (df_R - df_F)) / (SSE_F / df_F)
p_value <- pf(F_star, df_R - df_F, df_F, lower.tail = FALSE)

# ---------------------------------------------------------
# [Lec 08-1] 질적 변수(더미 변수)와 상호작용항
# ---------------------------------------------------------
group <- factor(c("A", "A", "B", "B", "B")) # A, B 그룹
# x1:group 은 그룹에 따라 기울기가 달라지는 '상호작용(Interaction)'을 의미
fit_dummy <- lm(Y ~ X1 + group + X1:group) 
# 단축 문법: lm(Y ~ X1 * group) 와 동일함

# ---------------------------------------------------------
# [Lec 08-2] 다항회귀와 중심화 (다중공선성 방지)
# ---------------------------------------------------------
# X1과 X1^2을 그냥 넣으면 상관관계가 매우 높아 VIF가 폭발함
# fit_poly_bad <- lm(Y ~ X1 + I(X1^2)) 

# 중심화(Centering): 평균을 빼주어 직교성을 확보
x1_centered <- X1 - mean(X1)
fit_poly_good <- lm(Y ~ x1_centered + I(x1_centered^2))

# ---------------------------------------------------------
# [Lec 09] 변수 선택법 (Stepwise Selection)
# ---------------------------------------------------------
fit_full <- lm(Y ~ X1 + X2) # 후보 변수가 많다고 가정
fit_null <- lm(Y ~ 1)       # 절편만 있는 모형

# 전진선택법(Forward), 후진제거법(Backward), 단계적(Stepwise) 방법
# 방향(direction) 옵션에 따라 달라지며, 기본적으로 AIC를 기준으로 최소화함
step_model <- step(fit_null, 
                   scope = list(lower = fit_null, upper = fit_full), 
                   direction = "both") # "forward" 또는 "backward"

# (참고) 강의자료에 등장한 olsrr 패키지를 이용한 모든 가능한 부분집합
# library(olsrr)
# k <- ols_step_all_possible(fit_full)
# plot(k) # Cp, AIC, R^2_adj 등을 시각적으로 비교 가능

# ---------------------------------------------------------
# [Lec 10] 모형 진단 종합 세트
# ---------------------------------------------------------
fit <- lm(Y ~ X1 + X2)

# 1. 다중공선성 진단 (VIF)
# library(car) # car 패키지 필수
# vif_values <- vif(fit) # 10 이상이면 심각한 다중공선성 의심

# 2. X공간의 이상치 진단: 레버리지(지렛대 값)
# 앞서 구한 투영행렬 H의 대각원소와 동일: diag(H)
h_ii <- hatvalues(fit)
leverage_threshold <- 2 * p / n # 통상적인 임계값

# 3. Y공간의 이상치 진단: 스튜던트화 잔차
# (단순 잔차를 표준화하여 t분포를 따르게 함)
r_student <- rstudent(fit) # 외적 스튜던트화 잔차 (삭제 잔차 기반)
r_stand <- rstandard(fit)  # 내적 스튜던트화 잔차

# 4. 전체 영향관측값 진단: Cook's Distance
# 레버리지(X의 특이성)와 잔차(Y의 특이성)가 동시에 클 때 발생
cooks_D <- cooks.distance(fit)
# plot(fit, which = 4) # Cook's D를 시각화하는 기본 플롯

# 5. 추가변수그림 (Added-Variable Plot)
# 다른 변수들의 영향을 통제한 후, 특정 변수 X가 Y를 얼마나 설명하는지(기울기) 확인
# library(car)
# avPlots(fit)

#행렬 총 정리
# -------------------------------------------------------------
# 0. 필수 기초 세팅 (시험 데이터 받자마자 실행할 것)
# -------------------------------------------------------------
# 데이터 Y와 설명변수 X1, X2가 주어졌다고 가정
n <- length(Y)
p <- 3 # 베타의 개수 (절편 포함)
Y_mat <- matrix(Y, ncol=1)
X_mat <- cbind(1, X1, X2) # 절편항 1벡터 추가 절대 잊지 말 것!

I <- diag(n)                   # n x n 단위행렬 (Identity Matrix)
J <- matrix(1, nrow=n, ncol=n) # 모든 원소가 1인 n x n 행렬

# -------------------------------------------------------------
# 1. 추정 및 진단 (Estimation & Diagnostics)
# -------------------------------------------------------------
# (1) 회귀계수 베타햇 (Beta hat)
XTX_inv <- solve(t(X_mat) %*% X_mat)
betahat <- XTX_inv %*% t(X_mat) %*% Y_mat

# (2) 투영행렬 (Hat Matrix) : Y를 Yhat 공간으로 투영시키는 행렬
H <- X_mat %*% XTX_inv %*% t(X_mat)

# (3) 레버리지 (Leverage) : X 공간에서의 이상치
h_ii <- diag(H)

# -------------------------------------------------------------
# 2. 적합값, 잔차, 제곱합 분해 (Sum of Squares)
# -------------------------------------------------------------
# (1) 적합값 (Yhat)
Y_hat <- H %*% Y_mat

# (2) 잔차 (Residuals)
e <- (I - H) %*% Y_mat

# (3) 제곱합 3형제 (매우 중요!)
SST <- t(Y_mat) %*% (I - (1/n)*J) %*% Y_mat  # 총제곱합 (평균을 뺀 변동)
SSE <- t(Y_mat) %*% (I - H) %*% Y_mat        # 오차제곱합 (e'e 와 동일)
SSR <- t(Y_mat) %*% (H - (1/n)*J) %*% Y_mat  # 회귀제곱합 (SST - SSE 와 동일)

# (4) 오차분산 추정 (MSE)
MSE <- as.numeric(SSE / (n - p))

# -------------------------------------------------------------
# 3. 분산과 신뢰구간 (Variances)
# -------------------------------------------------------------
# (1) 회귀계수들의 분산-공분산 행렬
Cov_betahat <- MSE * XTX_inv
# 여기서 대각원소에 루트를 씌우면 회귀계수의 표준오차(se)가 됨
se_beta <- sqrt(diag(Cov_betahat))

# (2) 특정 조건 X_h에서의 평균반응(Mean Response) E(Y_h)의 분산
X_h <- matrix(c(1, 80, 85), ncol=1) # 3x1 벡터 형태
Var_Y_hat_h <- MSE * (t(X_h) %*% XTX_inv %*% X_h)

# (3) 특정 조건 X_h에서의 '새로운 개별 관측치' 예측값(Y_h_new)의 분산
# (평균반응의 분산에 오차항의 분산인 MSE를 한 번 더 더해줌)
Var_Y_new_h <- MSE + MSE * (t(X_h) %*% XTX_inv %*% X_h)
# 또는 수식으로: MSE * (1 + t(X_h) %*% XTX_inv %*% X_h)
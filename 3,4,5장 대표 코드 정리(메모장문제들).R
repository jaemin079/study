# ==========================================
# 1. 모형 진단 및 Box-Cox 변환
# ==========================================
# 필요한 패키지 로드 (시험 환경에 따라 내장 함수만 써야 할 수도 있음)
# install.packages(c("lmtest", "MASS"))
library(lmtest)
library(MASS)

# 가정이 위배되는 가상의 비선형 데이터 생성
set.seed(100)
x <- 1:50
y <- exp(0.1 * x) + rnorm(50, 0, 2) # 지수적 증가 형태

model <- lm(y ~ x)

# 1-1. 잔차 산점도 (등분산성/선형성 시각적 확인)
par(mfrow=c(1, 2))
plot(model$fitted.values, model$residuals, 
     main="Residuals vs Fitted", xlab="Fitted values", ylab="Residuals", pch=19)
abline(h = 0, col="red", lty=2)

# 1-2. 정규성 Q-Q Plot
qqnorm(model$residuals, main="Normal Q-Q Plot")
qqline(model$residuals, col="blue")
par(mfrow=c(1, 1))

# 1-3. 정규성 검정 (Shapiro-Wilk)
# H0: 정규분포를 따른다
shapiro.test(model$residuals)

# 1-4. 등분산성 검정 (Breusch-Pagan test)
# H0: 오차의 분산이 일정하다
bptest(model)

# 1-5. Box-Cox 변환을 통한 최적의 lambda 찾기
bc <- boxcox(model, lambda = seq(-2, 2, by=0.1), plotit = TRUE)
best_lambda <- bc$x[which.max(bc$y)]
cat("최적의 lambda:", best_lambda, "\n")

# 변환된 Y로 새로운 모형 적합 (예: lambda가 0에 가깝다면 log 변환)
model_transformed <- lm(log(y) ~ x)

# ==========================================
# 2. 동시추론 (Bonferroni & Working-Hotelling)
# ==========================================
# 앞서 사용한 표 3.4 데이터 재사용
X <- c(1, 2, 3, 4, 4, 5, 6, 6, 7, 8, 9, 9, 10, 10)
Y <- c(23, 29, 49, 64, 74, 87, 96, 97, 109, 119, 149, 145, 154, 166)
n <- length(X)
model <- lm(Y ~ X)

alpha <- 0.05
g <- 2 # 추정할 모수의 개수 (beta0, beta1)
df <- n - 2

# 2-1. Bonferroni 동시 신뢰구간 (B 승수 계산)
# 유의수준을 alpha / (2*g) 로 나누어 계산
B_multiplier <- qt(1 - alpha / (2 * g), df)

sum_mod <- summary(model)
beta0_hat <- sum_mod$coefficients[1, 1]
beta1_hat <- sum_mod$coefficients[2, 1]
se_beta0 <- sum_mod$coefficients[1, 2]
se_beta1 <- sum_mod$coefficients[2, 2]

cat("[Bonferroni 동시 신뢰구간]\n")
cat("beta0:", beta0_hat - B_multiplier*se_beta0, "~", beta0_hat + B_multiplier*se_beta0, "\n")
cat("beta1:", beta1_hat - B_multiplier*se_beta1, "~", beta1_hat + B_multiplier*se_beta1, "\n\n")

# 2-2. Working-Hotelling 신뢰대 승수 (W 승수 계산)
# W = sqrt(2 * F(1-alpha; 2, n-2))
W_multiplier <- sqrt(2 * qf(1 - alpha, 2, df))
cat("Working-Hotelling W 승수:", W_multiplier, "\n")
cat("t-승수(qt(0.975, df)): ", qt(1 - alpha/2, df), "보다 항상 크다는 것을 확인할 수 있음.\n")

# ==========================================
# 3. 행렬을 통한 단순회귀모형 분석
# ==========================================
# X, Y 벡터 준비 (절편항 추가)
Y_mat <- as.matrix(Y)
X_mat <- cbind(1, X) # 첫 번째 열이 모두 1인 설계행렬 구성 (절편항)

# 3-1. 최소제곱추정량 beta_hat = (X'X)^-1 X'Y 계산
# t(): 전치행렬 (Transpose), %*%: 행렬의 곱, solve(): 역행렬 (Inverse)
X_trans <- t(X_mat)
beta_hat_mat <- solve(X_trans %*% X_mat) %*% X_trans %*% Y_mat

cat("행렬 연산으로 구한 회귀계수:\n")
print(beta_hat_mat) # lm(Y~X) 결과와 완벽히 동일해야 함

# 3-2. 모자행렬(Hat Matrix) H = X(X'X)^-1 X' 계산
H <- X_mat %*% solve(X_trans %*% X_mat) %*% X_trans

# 3-3. 적합값 Y_hat = H * Y 계산
Y_hat_mat <- H %*% Y_mat

cat("\n행렬 연산으로 구한 적합값 (처음 5개):\n")
print(head(Y_hat_mat, 5))

# 3-4. 잔차 벡터 e = (I - H)Y 계산
I <- diag(n) # n x n 항등행렬 (단위행렬)
e_mat <- (I - H) %*% Y_mat

# ==========================================
# 1. 행렬의 생성 (Creation)
# ==========================================
cat("--- 1. 행렬의 생성 ---\n")

# 1-1. 벡터를 이용한 행렬 생성 (기본적으로 열(column) 방향으로 채워짐)
# 1부터 6까지의 숫자로 2행 3열 행렬 생성
A <- matrix(1:6, nrow = 2, ncol = 3)
cat("행렬 A (2x3):\n"); print(A)

# 1-2. 행(row) 방향으로 채우기 (byrow = TRUE)
B <- matrix(1:6, nrow = 2, ncol = 3, byrow = TRUE)
cat("행렬 B (byrow=TRUE):\n"); print(B)

# 1-3. 벡터들을 합쳐서 행렬 만들기
v1 <- c(1, 2, 3)
v2 <- c(4, 5, 6)
C_col <- cbind(v1, v2) # Column bind: 열 기준으로 묶기 (3x2 행렬)
C_row <- rbind(v1, v2) # Row bind: 행 기준으로 묶기 (2x3 행렬)


# ==========================================
# 2. 행렬의 기본 연산 (사칙연산)
# ==========================================
cat("\n--- 2. 행렬의 사칙연산 ---\n")
A <- matrix(c(1, 2, 3, 4), nrow=2) # 2x2 행렬
B <- matrix(c(5, 6, 7, 8), nrow=2) # 2x2 행렬

# 2-1. 행렬의 덧셈과 뺄셈 (대응하는 원소끼리 연산)
cat("A + B:\n"); print(A + B)
cat("A - B:\n"); print(A - B)

# 2-2. 스칼라 곱 (행렬의 모든 원소에 상수 곱하기)
cat("3 * A:\n"); print(3 * A)


# ==========================================
# 3. 행렬의 곱셈과 전치 (핵심 연산!)
# ==========================================
cat("\n--- 3. 행렬의 곱셈과 전치 ---\n")

# 3-1. 행렬의 곱셈 (Matrix Multiplication)
# [주의] R에서 '*' 기호는 원소끼리의 곱(Element-wise)입니다. 
# 진정한 행렬 곱셈은 '%*%' 기호를 사용해야 합니다!
cat("A %*% B (행렬 곱셈):\n"); print(A %*% B)

# 3-2. 전치 행렬 (Transpose Matrix, A')
# 행과 열을 바꿈 (회귀분석에서 X'X를 구할 때 필수)
A_t <- t(A)
cat("행렬 A의 전치 (t(A)):\n"); print(A_t)


# ==========================================
# 4. 특수 행렬 (Identity & Diagonal)
# ==========================================
cat("\n--- 4. 특수 행렬 ---\n")

# 4-1. 단위행렬 (Identity Matrix, I)
# 대각선 원소가 1이고 나머지가 0인 정방행렬 (n x n)
I_3 <- diag(3) # 3x3 단위행렬 생성
cat("3x3 단위행렬 (I):\n"); print(I_3)

# 4-2. 대각행렬 (Diagonal Matrix) 추출 및 생성
# 기존 행렬의 대각 원소만 추출하거나, 특정 벡터를 대각 원소로 하는 행렬 생성
cat("행렬 A의 대각원소:", diag(A), "\n")
D <- diag(c(10, 20, 30))
cat("특정 대각원소를 가진 대각행렬:\n"); print(D)


# ==========================================
# 5. 역행렬과 행렬식 (Inverse & Determinant)
# ==========================================
cat("\n--- 5. 역행렬과 행렬식 ---\n")

# 5-1. 역행렬 (Inverse Matrix, A^-1)
# 회귀계수 추정치 beta_hat = (X'X)^-1 X'Y 에서 '-1' 승에 해당하는 부분!
# 역행렬이 존재하려면 정방행렬이어야 하며, 행렬식이 0이 아니어야 함.
A_inv <- solve(A)
cat("행렬 A의 역행렬 (solve(A)):\n"); print(A_inv)

# 역행렬 성질 확인: A %*% A_inv = I (단위행렬이 나오는지 확인)
cat("A %*% A_inv (단위행렬 형태가 됨을 확인):\n"); print(round(A %*% A_inv, 10))

# 5-2. 행렬식 (Determinant, |A|)
# 행렬식이 0이면 역행렬이 존재하지 않음(다중공선성 문제 확인 시 등장)
cat("행렬 A의 행렬식 (det(A)):", det(A), "\n")


# ==========================================
# 6. [복습] 단순회귀분석을 위한 최종 행렬 연산 요약
# ==========================================
cat("\n--- 6. 회귀분석 실전 요약 ---\n")
# X: 설계행렬 (첫 열은 1, 두 번째 열은 예측변수)
# Y: 반응변수 벡터
# beta_hat <- solve(t(X) %*% X) %*% t(X) %*% Y  # 최소제곱추정량
# H <- X %*% solve(t(X) %*% X) %*% t(X)        # 모자(Hat) 행렬
# Y_hat <- H %*% Y                             # 적합값
# e <- Y - Y_hat                               # 잔차 (또는 (I - H) %*% Y)
cat("이 요약 파트의 공식들이 코드로 어떻게 표현되는지 눈에 익혀두세요!\n")

# ==========================================
# 5. 이상치 및 영향점 탐지 (Lec03)
# ==========================================
# 정상적인 데이터에 극단적인 이상치(영향점) 하나가 포함된 가상 데이터 생성
set.seed(2023)
x <- c(1:20, 40) # 40이라는 극단적인 X값 추가
y <- 2 * x + rnorm(21, 0, 2)
y[21] <- 10 # X=40일 때 Y값을 비정상적으로 낮게 설정 (영향점 생성)

model_inf <- lm(y ~ x)

# 1-1. 지레값(Leverage, Hat values) 계산
# 기준: 보통 2p/n (단순회귀에서 p=2이므로 4/n)을 넘으면 지레값이 크다고 판단
lev <- hatvalues(model_inf)
cat("최대 지레값 관측치 번호:", which.max(lev), "/ 값:", max(lev), "\n")

# 1-2. 스튜던트화 잔차(Studentized Residuals) 계산
# 기준: 보통 절대값이 2 또는 3을 넘으면 이상치(Outlier)로 의심
stu_res <- rstudent(model_inf)
cat("최대 스튜던트화 잔차 관측치 번호:", which.max(abs(stu_res)), "\n")

# 1-3. 쿡의 거리 (Cook's Distance) 계산
# 기준: 지레값과 잔차를 동시에 고려. 보통 1(또는 4/n)을 넘으면 심각한 영향점으로 판단
cooks_d <- cooks.distance(model_inf)
cat("최대 쿡의 거리 관측치 번호:", which.max(cooks_d), "/ 값:", max(cooks_d), "\n")

# 1-4. 영향점 진단 시각화 (시험에서 그래프 해석 문제로 자주 나옴)
par(mfrow=c(2, 2))
plot(model_inf) # 4번째 그래프(Residuals vs Leverage)에서 우측 하단/상단에 벗어난 점 확인
par(mfrow=c(1, 1))

# 영향점(21번째 데이터)을 제거한 후 모형 비교
model_clean <- lm(y[-21] ~ x[-21])
cat("영향점 포함 기울기:", coef(model_inf)[2], "\n영향점 제거 기울기:", coef(model_clean)[2], "\n")

# ==========================================
# 6. 적합결여검정 (Lack of Fit Test)
# ==========================================
# 동일한 X에 대해 여러 번 측정한 가상 데이터
x_rep <- c(1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4)
y_rep <- c(2.1, 2.3, 2.0,  5.0, 5.2, 5.1,  9.5, 9.8, 9.6,  16.1, 16.5, 16.2) # 이차 함수 형태

# 2-1. 축소모형 (단순선형회귀모형 적합)
model_reduced <- lm(y_rep ~ x_rep)

# 2-2. 완전모형 (X를 범주형 요인(Factor)으로 취급하여 각 그룹별 평균을 적합)
# 이렇게 하면 각 X 그룹 내의 변동인 '순수오차(Pure Error)'를 구할 수 있습니다.
model_full <- lm(y_rep ~ as.factor(x_rep))

# 2-3. 적합결여검정 수행 (분산분석)
# H0: 단순선형모형이 적합하다 (적합결여가 없다)
# H1: 단순선형모형이 적합하지 않다
lof_test <- anova(model_reduced, model_full)
print(lof_test)

# 출력 결과 해석:
# Pr(>F) 값이 0.05보다 매우 작다면 H0를 기각. 즉, 단순선형모형으로는 부족하며 
# 2차항 등을 추가해야 한다는 의미입니다.

# ==========================================
# 3. 행렬 연산을 통한 표준오차 및 분산-공분산 행렬 도출
# ==========================================
# 앞선 연습문제 데이터 재활용
X <- c(1, 2, 3, 4, 4, 5, 6, 6, 7, 8, 9, 9, 10, 10)
Y <- c(23, 29, 49, 64, 74, 87, 96, 97, 109, 119, 149, 145, 154, 166)
n <- length(X)

X_mat <- cbind(1, X)
Y_mat <- as.matrix(Y)
X_trans <- t(X_mat)
X_t_X_inv <- solve(X_trans %*% X_mat) # (X'X)^-1

# 3-1. 회귀계수 벡터
beta_hat <- X_t_X_inv %*% X_trans %*% Y_mat

# 3-2. 잔차 및 잔차제곱합(SSE), 평균제곱오차(MSE, s^2) 계산
Y_hat_mat <- X_mat %*% beta_hat
e_mat <- Y_mat - Y_hat_mat

SSE <- sum(e_mat^2)
MSE <- SSE / (n - 2) # s^2 추정치

# 3-3. 추정된 분산-공분산 행렬: MSE * (X'X)^-1
# 이 행렬의 대각원소가 각각 Var(beta0_hat)과 Var(beta1_hat) 입니다.
cov_matrix <- MSE * X_t_X_inv
cat("회귀계수의 분산-공분산 행렬:\n"); print(cov_matrix)

# 3-4. 회귀계수의 표준오차 (분산에 루트)
se_beta0 <- sqrt(cov_matrix[1, 1])
se_beta1 <- sqrt(cov_matrix[2, 2])

cat("\n행렬 연산으로 유도한 표준오차:\n")
cat("SE(beta0):", se_beta0, "\n")
cat("SE(beta1):", se_beta1, "\n")

# 검증: lm() 결과와 일치하는지 확인
# summary(lm(Y~X))$coefficients
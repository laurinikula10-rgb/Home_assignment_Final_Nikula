clear all; close all; clc;
addpath('C:\Users\lauri\casadi-3.7.2-windows64-matlab2018b'); import casadi.*; 

%% Q1
C = [0 1 0 0 0 0;
    0 0 1 0 0 0;
    0 0 0 1 0 0]; % Output matrix
Nx = 6; Ny = 3;
dt = 0.01; % h
T_sim = 6; % h
N_sim = T_sim/dt; 
%x = MX.sym('x', Nx);
Sw = sqrt(dt)*diag([0.0001, 0.0001, 0.01, 0.01, 0.1, 1]);
Sv = diag([0.005, 0.2, 0.2]);
u = [190; -4495];

x = zeros(Nx,N_sim);
y = zeros(Ny, N_sim-1);

x(:,1) = [1.235; 0.9; 134; 128; 0; 0];

rng(123);  
W = Sw*randn(Nx, N_sim-1);
V = Sv*randn(Ny, N_sim-1);

y(:,1) = C*x(:,1) + V(:,1);

for j = 1:N_sim-1
    x(:,j+1) = f_rk4(x(:,j), u, dt) + W(:,j);
    y(:,j+1) = C*x(:,j+1) + V(:,j);
end
t = 1:N_sim;

f_plot(t,x,y)
cA_in_avg = mean(x(1,:) + x(5,:)); 
cA_in_std = std(x(1,:) + x(5,:)); 

TK_in_avg = mean(x(3,:) + x(3,:)); 
TK_in_std = std(x(6,:) + x(6,:)); 
cB_avg = mean(y(2,:));
cB_std = std(y(2,:));

%% Q2
% Minimization
Nu = 2;
Q_ref = diag([0.001 100 0.001]);
y_ref = [0.9; 134; 128];
opti = casadi.Opti();
x_ref_opti = opti.variable(6,1);
u_Q2_opti = opti.variable(2,1);
opti.subject_to(f(x_ref_opti, u_Q2_opti) == 0);
opti.subject_to(50 <= u_Q2_opti(1) <= 350);
opti.subject_to(-8500 <= u_Q2_opti(2) <= 0);
e = C*x_ref_opti - y_ref;       % 3x1 virhevektori
opti.minimize(dot(e, Q_ref*e));
opti.solver('ipopt');
opti.solve();
x_ref_val = opti.value(x_ref_opti);
u_ref_val = opti.value(u_Q2_opti);

% Linearization

x_sym = MX.sym('x_sym', Nx); u_sym = MX.sym('u_sym',Nu);
df_dz = Function('df_dx', {x_sym,u_sym}, {jacobian(f(x_sym,u_sym),[x_sym;u_sym])});
AB = full(df_dz(x_ref_val, u_ref_val));
AB_d = expm([AB;zeros(2,8)]*dt);
A_dt = AB_d(1:6, 1:6);
B_dt = AB_d(1:6, 7:end);
A_eig = eig(A_dt)


%% Q3 Optimal output-feedback control


% RHE section
Ne = 25;
y_Q3 = zeros(Ny,N_sim-1); x_Q3 = zeros(Nx,N_sim);
x_Q3(:,1) = x(:,1); 
x_hat = zeros(Nx,N_sim-1);
Qe = diag(1./diag(Sv).^2); Re = diag(1./diag(Sw).^2);

x_RHE = opti.variable(Nx, Ne);
W_delta = opti.variable(Nx,Ne-1);

Y_data = opti.parameter(Ny,Ne);
U_data = opti.parameter(Nu,Ne);
V_RHE = 0;
for j = 1:Ne-1
    e_RHE = C*x_RHE(:,j)-Y_data(:,j);
    V_RHE = V_RHE + e_RHE'*Qe*e_RHE + W_delta(:,j)'*Re*W_delta(:,j);
end
e_RHE = C*x_RHE(:,j) - Y_data(:,j);
V_RHE = V_RHE + e_RHE'*Qe*e_RHE;
opti.minimize(V_RHE);
% constricts: 
for k = 1:Ne-1
    opti.subject_to(x_RHE(:,k+1)== A_dt*x_RHE(:,k) + B_dt*U_data(:,k)+W_delta(:,k));
end
solver_RHE = struct('print_time',0,'ipopt',struct('print_level',0));
opti.solver('ipopt',solver_RHE);
K_RHE  = opti.to_function('K_RHE', {Y_data, U_data}, {x_RHE(:, Ne)});


% RHC section
Nc = 25;
Qf = diag([10 10000 1 1 0 0]);
R = diag([1e-4 1e-6]);
u_Q3 = zeros(Nu,N_sim-1);
u_RHC = opti.variable(Nu,Nc-1);
x_RHC = opti.variable(Nx,Nc);
x0_RHC = opti.parameter(Nx, 1);
u_min = [50; -8500]; u_max = [350; 0];

V_RHC = 0;

for l = 1:Nc-1
    x_delta = x_RHC(:,l) - x_ref_val;   
    u_delta = u_RHC(:,l);               
    V_RHC = V_RHC + x_delta'*Qf*x_delta + u_delta'*R*u_delta;
end
x_delta = x_RHC(:,Nc) - x_ref_val;
V_RHC = V_RHC + x_delta'*Qf*x_delta;


opti.minimize(V_RHC);
opti.subject_to(x_RHC(:,1) == x0_RHC);
for m = 1:Nc-1
    opti.subject_to(x_RHC(:,m+1) == A_dt*x_RHC(:,m) + B_dt*u_RHC(:,m));
    opti.subject_to(u_min <= u_RHC(:,m));
    opti.subject_to(u_RHC(:,m) <= u_max);
end

solver_RHC = struct('print_time',0,'ipopt',struct('print_level',0));
opti.solver('ipopt',solver_RHC);
K_RHC= opti.to_function('K_RHC', {x0_RHC}, {u_RHC(:,1)});

% simulation itself
y_data_mat = repmat(C*x(:,1),1,Ne);
u_data_mat = repmat(u_ref_val,1,Ne);

for n = 1:N_sim -1
   y_current = C*x_Q3(:,n) + Sv*randn(Ny,1);
   y_data_mat = [y_data_mat(:,2:Ne) y_current];
   if n == 1 
       u_prev = u_ref_val;
   else
       u_prev = u_Q3(:,n-1);
   end
   u_data_mat = [u_data_mat(:,2:Ne) u_prev];
   x_hat(:,n) = full(x_ref_val + K_RHE(y_data_mat - y_ref, u_data_mat));
   u_delta = full(K_RHC(x_hat(:,n)));
   u_Q3(:,n) = u_ref_val  + u_delta;
   x_Q3(:,n+1) = f_rk4(x_Q3(:,n), u_Q3(:,n), dt) + Sw*randn(Nx,1);

end

f_plot_Q3(t,x,x_Q3);

%% functions
function dxdt = f(x,u)
    % parameters:
    k_0i = [1.287e12; 1.287e12; 9.043e9]; % 1/h 1/h l/mol h^-1
    proo = 0.9342; %kg/l
    V = 10; % l
    c_Ai = 5.1; c_Bi = 0; % mol
    Ei_R = [9758.3; 9758.3; 8560]; %K
    C_p = 3.01; C_pK = 2; %kJ/kg K^-1
    m_K = 5.0; %kg
    deltaH_ABR = 4.2; deltaH_BCR = -11; deltaH_ADR = -41.85; % kJ/mol
    UA = 866.88; % kJ/ h K^-1
    T_i = 130; %K
    k_T = zeros(3,1);
    k_T = k_0i .* exp(-Ei_R ./ (x(3) + 273.15));
    deltaH_R = deltaH_ABR*k_T(1)*x(1) + deltaH_BCR*k_T(2)*x(2) + deltaH_ADR*k_T(3)*x(1)^2;
    r1 = u(1)/V * ((c_Ai + x(5)) - x(1)) - k_T(1)*x(1) - k_T(3)*x(1)^2;
    r2 = u(1)/V *(c_Bi - x(2)) + k_T(1)*x(1) - k_T(2)*x(2);
    r3 = u(1)/V *(T_i + x(6) - x(3)) + UA/(V*proo*C_p)*(x(4)-x(3)) -1/(proo*C_p) * deltaH_R;
    r4 = 1/(m_K*C_pK) *(u(2)+UA*(x(3)-x(4)));
    r5 = -0.1*x(5);
    r6 = -0.01*x(6);
    dxdt = [r1; r2; r3; r4; r5; r6];
   
end

function xp = f_rk4(x,u,dt)
    k1 = f(x,             u);
    k2 = f(x + dt/2*k1,   u);
    k3 = f(x + dt/2*k2,   u);
    k4 = f(x + dt*k3,     u);

    xp = x + dt/6*(k1 + k2*2 + k3*2 + k4);
end 

function f_plot(t,x,y)

 figure; clf;
   %% States  
   % ===== consentrations =====
   subplot(6,2,[1 3]); hold on
   stairs(t/100,x(1,:),'b','LineWidth',1.3);
   stairs(t/100,x(2,:),'r','LineWidth',1.3);
   title('Concentrations in Reactor')
   ylabel('Concentration [mol/L]')
   legend('c_A','c_B','Location','best')
   grid on

   % ===== Temperatures =====
   subplot(6,2,[5 7]); hold on
   stairs(t/100,x(3,:),'b','LineWidth',1.3);
   stairs(t/100,x(4,:),'r','LineWidth',1.3);
   title('Temperatures')
   ylabel('Temperature [K]')
   legend('T (Reactor)','T_K (Jacket)','Location','best')
   grid on

   % ===== disturdances =====
   subplot(6,2,[9 11]); hold on
   stairs(t/100,x(5,:),'b','LineWidth',1.3);
   stairs(t/100,x(6,:),'r','LineWidth',1.3);
   title('Disturbances')
   xlabel('Time [h]')
   ylabel('Deviation')
   legend('d_A','d_T','Location','best')
   grid on
% Measurements
   % Measured c_B
   subplot(6,2,[2 4 6]); hold on
   stairs(t/100,y(1,:),'k','LineWidth',1.3);
   title('Measured c_B')
   ylabel('Concentration [mol/L]')
   grid on

   % measured temperatures
   subplot(6,2,[8 10 12]); hold on
   stairs(t,y(2,:),'b','LineWidth',1.3);
   stairs(t,y(3,:),'g','LineWidth',1.3);
   title('Measured Temperatures')
   xlabel('Time [h]')
   ylabel('Temperature [K]')
   legend('T','T_K','Location','best')
   grid on

 

end


function f_plot_Q3(t,x_open,x_closed)

    figure; clf;

    % ===== c_A =====
    subplot(2,2,1); hold on;
    stairs(t/100,x_open(1,:),'b','LineWidth',1.2)
    stairs(t/100,x_closed(1,:),'k--','LineWidth',1.4)
    title('c_A')
    xlabel('Time [h]')
    ylabel('Concentration [mol/L]')
    legend('Open-loop','Closed-loop','Location','best')
    grid on

    % ===== c_B =====
    subplot(2,2,2); hold on;
    stairs(t/100,x_open(2,:),'r','LineWidth',1.2)
    stairs(t/100,x_closed(2,:),'k--','LineWidth',1.4)
    yline(0.9,'g--','LineWidth',1.2);
    title('c_B (Controlled variable)')
    xlabel('Time [h]')
    ylabel('Concentration [mol/L]')
    legend('Open-loop','Closed-loop','Setpoint','Location','best')
    grid on

    % ===== Reactor Temperature =====
    subplot(2,2,3); hold on;
    stairs(t/100,x_open(3,:),'b','LineWidth',1.2)
    stairs(t/100,x_closed(3,:),'k--','LineWidth',1.4)
    yline(134,'g--','LineWidth',1.2);
    title('Reactor Temperature T')
    xlabel('Time [h]')
    ylabel('Temperature [K]')
    legend('Open-loop','Closed-loop','Setpoint','Location','best')
    grid on

    % ===== Jacket Temperature =====
    subplot(2,2,4); hold on;
    stairs(t/100,x_open(4,:),'m','LineWidth',1.2)
    stairs(t/100,x_closed(4,:),'k--','LineWidth',1.4)
    yline(128,'g--','LineWidth',1.2);
    title('Jacket Temperature T_K')
    xlabel('Time [h]')
    ylabel('Temperature [K]')
    legend('Open-loop','Closed-loop','Setpoint','Location','best')
    grid on

end
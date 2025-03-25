function [A, b, Amat, B, nx, ny, nt, delta, delta_OBO, x_true] = generate_PAT(nx, ny, nt, problem_type)
%nx = 128;
opts.phantomImage = 'smooth'; opts.sm = true;
default_angles = linspace(0,360,360+1);
default_angles = default_angles(2:end);
%nt = 20; % number of time points
Amat = cell(nt,1);
switch problem_type
    case 1
for i = 1:nt
  opts.angles = default_angles(i:40:end);
  [A1,b,x_true, ProbInfo] = PRspherical(nx,opts);
  Amat{i} = A1;
end
    case 2
for i = 1:nt
  opts.angles = default_angles(i:30:end);
  [A1,b,x_true, ProbInfo] = PRblur(nx);
  Amat{i} = A1;
end
end
saveA = [];
for i = 1: nt
    saveA = [saveA;Amat{i}];
end
A = blockDiag(nx,Amat);
x_true = dynamic(nt,4,nx); % Rotating Gaussians
x_true = reshape(x_true,nx,nx,nt);
% vis3d(x_true,jet)
%% Generate the data one by one and add noise
for i = 1:nt
sigma = 0.01;
Ai = Amat{i};
xt = x_true(:, :, i);
b = Ai*xt(:);
e=randn(size(b));
e=e/norm(e)*norm(b)*sigma;
delta_OBO(i)=norm(e);
b=b+e;
disp(i)
disp(size(e))
ee(:, i) = e;
disp(size(ee))
B(:, i) = b;
end
b = B(:);
eall = ee(:);
delta = norm(eall);
end
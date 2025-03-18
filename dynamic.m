function x_true = dynamic(T, ex, n)
%
% x_true = dynamic(T, ex,n)
%
% This function constructs a sequence of images.
%
% Input:
%    T = number of temporal images
%   ex = example
%    n = size of each image is n x n
% Output:
%   x_true = 3D array of images
%
% J. Chung, 10/2017

if nargin<3
  n = 128; % default image size
end
switch ex
  case 1
    % Random rotations of shepp logan
    A = randomSheppLogan(n-8);
    A = flipud(reshape(A,n,n));
    figure, imshow(A,[])
    
    x_true = zeros(n,n,T);
    for i = 1:T
      im = imrotate(A,5*randn^2,'bilinear','crop');
      x_true(:,:,i) = im;
    end
  case 2
    % Nonaffine
    A = zeros(n);
    [x,y] = meshgrid(-n/2:n/2-1,-n/2:n/2-1);
    if n==256
      A(x.^2 + y.^2 < 8500)=1;
      A(.75*(x-5).^2 + 1.5* (y+1).^2 < 5500)=.5;
      A(152:180, 100:160) = .35;
      A(105:110, 140:145) = .85;
      A(105:110, 130:135) = .65;
      A(105:110, 120:125) = .45;
    end
    if n==128
      A(x.^2 + y.^2 < 2000)=1;
      A(.75*(x-5).^2 + .85* (y+1).^2 < 1100)=.5;
      A(85:95, 50:80) = .75;
      A(45:50, 70:75) = .85;
      A(55:60, 60:65) = .65;
      A(45:50, 50:55) = .45;
    end
    
    [x,y] = meshgrid(linspace(-1,1,n),linspace(-1,1,n));
    k = 1;
    x_true = [];
    for t = logspace(-1,3,T)
      m1 = sin(5*t*(10^-5));
      m2 = sin(7*t*(10^-5));
      
      sx = 1 + nthroot(5*m1,4).*x + (nthroot(5*m1,4).*x).^2 + (nthroot(5*m1,4).*x).^3 + (nthroot(5*m1,4).*x).^4;
      sy = 1 + nthroot(5*m2,4).*y + (nthroot(5*m2,4).*y).^2 + (nthroot(5*m2,4).*y).^3 + (nthroot(5*m2,4).*y).^4;
      
      ssx = sx.*x;
      ssy = sy.*y;
      x_true(:,:,k) = interp2(x,y,A,ssx,ssy,'spline',0);
      k = k+1;
    end
       
  case 3
    %% Motion breathing
    %x_true_orig = double(imread('transverse1.jpg'));
    x_true_orig = double(imread('grain.tif'));
    x_true_orig(238:end,:) = 0;
    x_true_orig = flipud(x_true_orig);
    xx = padarray(x_true_orig,[20,20],0);
    x_true_orig = imresize(xx,128/296);
    %     x_true_orig = imresize(x_true_orig,.5);
    xx = zeros(128);
    xx(51:77,83:110) = x_true_orig(51:77,83:110);
    % -------- Set up problem -----------------------
    n = size(x_true_orig,1);
    
    % Get parameters defining the projection matrix
    % Angular range
    minAngle = 0;
    % maxAngle = 360;
    maxAngle = 90;
    dA       = 3;  % angular spacing
    %     dA       = 30;  % angular spacing
    
    angles = minAngle:dA:maxAngle-dA;
    nofAngles = numel(angles);
    
    nofRadii = ceil( n*sqrt(2) );
    
    % TRUE Gamma Parameters:
    nt = T;
    gammat = .03*cos(linspace(0,8*pi,nt));
    gammat = gammat + .01*sin(linspace(0,20*pi,nt));
    gammat = gammat*2;
    figure, plot(gammat)
    x_true = zeros(n*n,nt);
    for m = 1:nt
      Kmat = getMotion(gammat(m), n);
      %       x_true(:,m) = Kmat*x_true_orig(:);
      
      x_true(:,m) = Kmat*xx(:);
    end
    x_true = x_true(:);
  case 4 
    %% Anastasio dynamic object
    if n==128
      A = zeros(n);
      [x,y] = meshgrid(-n/2:n/2-1,-n/2:n/2-1);
      % Outer ring constant
      A(x.^2 + y.^2 < 2600)=.25;
      A(.75*(x+5).^2 + .85* (y+1).^2 < 1500)=.15;
      
      Aall = zeros(n*n,6); Aall(:,1) = A(:);
      
      x = x(:); y = y(:);
      Aall((x-10).^2 + (y+20).^2 < 65,2)= .8;
      Aall((x+10).^2 + (y+20).^2 < 25,3)=.65;      
      Aall((x-10).^2 + (y-10).^2 < 525,4)=.75;
      Aall((x-5).^2 + (y-10).^2 < 55,5)=.95;
      Aall((x-10).^2 + (y-20).^2 < 105,6)=.65;
      
      Tmat = ones(6,T);
      x = linspace(0,3,T);
      Tmat(2,:) = normpdf(x,0,1);
      x = linspace(-1,3,T);
      Tmat(3,:) = normpdf(x,0,1);
      x = linspace(-4,3,T);
      Tmat(4,:) = normpdf(x,0,1);
      x = linspace(-3,2,T);
      Tmat(5,:) = normpdf(x,0,1);
      x = linspace(-3,0,T);
      Tmat(6,:) = normpdf(x,0,1);
      
      x_true = Aall*Tmat;
      
    elseif n==256
      A = zeros(n);
      [x,y] = meshgrid(-n/2:n/2-1,-n/2:n/2-1);
      % Outer ring constant image
      A(x.^2 + y.^2 < 100^2)=.25;
      A(.75*(x+5).^2 + .85* (y+1).^2 < 80^2)=.15;
      
      Aall = zeros(n*n,6); Aall(:,1) = A(:);
      x = x(:); y = y(:);
      Aall((x+20).^2 + (y+40).^2 < 10^2,2)= 1.5;
      Aall((x-20).^2 + (y+40).^2 < 16^2,3)= .95;
      Aall((x-20).^2 + (y-20).^2 < 44^2,4)=.75;
      Aall((x-10).^2 + (y-20).^2 < 14^2,5)=.85;
      Aall((x-20).^2 + (y-40).^2 < 20^2,6)=.95;
      
      Tmat = ones(6,T);
      x = linspace(0,3,T);
      Tmat(2,:) = normpdf(x,0,1);
      x = linspace(-1,3,T);
      Tmat(3,:) = normpdf(x,0,1);
      x = linspace(-4,3,T);
      Tmat(4,:) = normpdf(x,0,1);
      x = linspace(-3,2,T);
      Tmat(5,:) = normpdf(x,0,1);
      x = linspace(-3,0,T);
      Tmat(6,:) = normpdf(x,0,1);
      
      x_true = Aall*Tmat;
    end
  case 5 % Evolution of smooth function from IRTools
    opts.phantomImage = 'smooth'; opts.sm = true;
    [~,~,xx, ProbInfo] = PRspherical(n+20,opts);
    
    nt = T; % number of temporal images
    gammat = .03*cos(linspace(0,8*pi,nt));
    gammat = gammat + .01*sin(linspace(0,20*pi,nt));
    gammat = gammat*2;
    x_true = zeros(n*n,nt);
    for m = 1:nt
      Kmat = getMotion(gammat(m), n+20);
      temp = reshape(Kmat*xx(:),n+20,n+20); 
      temp = temp(11:end-10,11:end-10);
      x_true(:,m) = temp(:);
    end
    x_true = x_true(:);
    
  case 6 % rotating Gaussians moving together
    x_true = rotgauss(n,n,T);
    x_true = x_true(:);
  case 7 % rotating Gaussians moving in different directions
    x_true = rotgauss(n,n,T,0); 
    x_true = x_true(:);
end
% vis3d(reshape(x_true,n,n,T),jet)
return

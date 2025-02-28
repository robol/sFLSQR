function N = norm(obj)
%NORM Summary of this function goes here
%   Detailed explanation goes here
    [~, R1] = qr(obj.U);
    [~, R2] = qr(obj.V);
    N = norm(R1*R2', 'fro');
end


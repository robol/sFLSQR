function X = tV(obj, rktrunc)
%TRUNC Summary of this function goes here
%   Detailed explanation goes here
    [Qu, Ru] = qr(obj.U, 0);
    [Qv, Rv] = qr(obj.V, 0);
    [Utrunc, Strunc, Vtrunc] = svd(Ru*Rv');
    Utrunc = Utrunc(:,1:min(size(Utrunc, 1),rktrunc));
    Strunc = Strunc(1:min(size(Vtrunc, 1),rktrunc),1:min(size(Vtrunc, 1),rktrunc));
    Vtrunc = Vtrunc(:,1:min(size(Vtrunc, 1),rktrunc));
    X = lr(Qu*Utrunc*Strunc, Qv*Vtrunc);
    
end

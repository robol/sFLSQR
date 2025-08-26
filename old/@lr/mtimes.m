function obj2 = mtimes(obj1, a)
%MTIMES Summary of this function goes here
%   Detailed explanation goes here
    if isobject(a)
        obj2 = lr(obj1.U*(obj1.V'*a.U),a.V);
    else
        obj2 = lr(a*obj1.U, obj1.V);
    end
end


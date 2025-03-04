function obj_plus = plus(objX,objY)
%PLUS Summary of this function goes here
%   Detailed explanation goes here
    obj_plus = lr([objX.U, objY.U], [objX.V, objY.V]);
    if size(obj_plus.U,2)>size(obj_plus.U,1) % TODO maybe minimum of the sizes
        obj_plus = lr(full(obj_plus), eye(size(obj_plus.U,1)));
    end      
end


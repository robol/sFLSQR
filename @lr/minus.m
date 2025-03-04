function obj_minus = minus(objX,objY)
%PLUS Summary of this function goes here
%   Detailed explanation goes here
    obj_minus = lr([objX.U, -objY.U], [objX.V, objY.V]); % TODO maybe minimum of the sizes
    if size(obj_minus.U,2)>size(obj_minus.U,1)
        obj_minus = lr(full(obj_minus), eye(size(obj_minus.U,1)));
    end      
end

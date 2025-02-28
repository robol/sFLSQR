function obj_minus = minus(objX,objY)
%PLUS Summary of this function goes here
%   Detailed explanation goes here
    obj_minus = lr([objX.U, -objY.U], [objX.V, objY.V]); 
end
